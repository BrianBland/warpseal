//! Single-call Ed25519 signature verification (`[s]B - [k]A == R`) using complete twisted
//! Edwards extended coordinates (`4M + 4S` dbl, `7M` affine Niels add, `8M` proj Niels add),
//! `w_B = 11` precomputed table, odd-only `w_A = 5` projective Niels table, and zero final
//! modular inversion.

use super::{
    field::{Fe, D, D2, SQRT_M1},
    scalar::{parse_canonical_le, reduce_512_mod_l},
    sha512::sha512_ram,
    table::ED25519_B_11BIT_51,
};

#[derive(Clone, Copy)]
struct Ext {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

#[derive(Clone, Copy)]
struct ProjNiels {
    ypx: Fe,
    ymx: Fe,
    z2: Fe,
    t2d: Fe,
}

impl Ext {
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    #[inline(always)]
    fn to_proj_niels(self) -> ProjNiels {
        ProjNiels {
            ypx: self.y.add(self.x),
            ymx: self.y.sub(self.x),
            z2: self.z.double(),
            t2d: self.t.mul(D2),
        }
    }

    /// Complete `a = -1` doubling (`dbl-2008-hwcd`: 4M + 4S).
    #[inline(always)]
    fn double(self) -> Self {
        let a = self.x.sqr();
        let b = self.y.sqr();
        let c = self.z.sqr().double();
        let h = a.add(b);
        let e = self.x.add(self.y).sqr().sub(h);
        let g = b.sub(a);
        let f = c.sub(g);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    /// Complete mixed affine Niels addition (`madd-2008-hwcd-3`: 7M).
    #[inline(always)]
    fn add_affine_niels(self, ypx2: Fe, ymx2: Fe, t2d2: Fe) -> Self {
        let a = self.y.sub(self.x).mul(ymx2);
        let b = self.y.add(self.x).mul(ypx2);
        let c = self.t.mul(t2d2);
        let d = self.z.double();
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    /// Complete projective Niels addition (`add-2008-hwcd-3`: 8M).
    #[inline(always)]
    fn add_proj_niels(self, q: ProjNiels, neg: bool) -> Self {
        let (ypx2, ymx2, t2d2) = if neg {
            (q.ymx, q.ypx, q.t2d.neg())
        } else {
            (q.ypx, q.ymx, q.t2d)
        };
        let a = self.y.sub(self.x).mul(ymx2);
        let b = self.y.add(self.x).mul(ypx2);
        let c = self.t.mul(t2d2);
        let d = self.z.mul(q.z2);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }
}

/// Decompress canonical RFC 8032 point `(x, y)` (rejects `y >= p`, non-square `u/v`, and `-0`).
#[inline]
fn decompress(bytes: &[u8; 32]) -> Option<(Fe, Fe)> {
    let (y, sign) = Fe::from_ed25519_y(bytes)?;
    let y2 = y.sqr();
    let u = y2.sub(Fe::ONE);
    let v = D.mul(y2).add(Fe::ONE);
    let v3 = v.sqr().mul(v);
    let v7 = v3.sqr().mul(v);
    let mut x = u.mul(v3).mul(u.mul(v7).pow_p58());
    let vx2 = v.mul(x.sqr());
    if vx2 != u {
        if vx2 != u.neg() {
            return None;
        }
        x = x.mul(SQRT_M1);
    }
    if x.is_zero() {
        if sign {
            return None; // Reject non-canonical -0
        }
    } else if x.is_odd() != sign {
        x = x.neg();
    }
    Some((x, y))
}

/// Compute `w`-bit wNAF of a 253-bit scalar into `out[0..255]`.
#[inline]
fn wnaf_253(s: &[u64; 4], w: usize, out: &mut [i16; 255]) -> usize {
    let mut carry = 0u64;
    let half = 1i32 << (w - 1);
    let full = 1i32 << w;
    let mask = (full - 1) as u64;
    let mut bit = 0usize;
    let mut top = 0usize;

    let get_bits = |b: usize| -> u64 {
        let word = b >> 6;
        let off = b & 63;
        let lo = if word < 4 { s[word] >> off } else { 0 };
        let hi = if off > 0 && word + 1 < 4 {
            s[word + 1] << (64 - off)
        } else {
            0
        };
        lo | hi
    };

    while bit < 255 {
        let cur = (get_bits(bit) & 1) + carry;
        if (cur & 1) == 0 {
            carry = cur >> 1;
            bit += 1;
            continue;
        }
        let window = ((get_bits(bit) & mask) + carry) as i32;
        if window >= half {
            out[bit] = (window - full) as i16;
            top = bit + 1;
            carry = 1;
        } else {
            out[bit] = window as i16;
            top = bit + 1;
            carry = 0;
        }
        bit += w;
    }
    top
}

/// Verify a single Ed25519 signature (`[s]B - [k]A == R`, canonical `s < L`, canonical `A` and `R`).
pub(crate) fn verify_ed25519(pubkey: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    let r_bytes: &[u8; 32] = sig[0..32].try_into().unwrap();
    let s_bytes: &[u8; 32] = sig[32..64].try_into().unwrap();

    let s = match parse_canonical_le(s_bytes) {
        Some(v) => v,
        None => return false,
    };
    let (ax, ay) = match decompress(pubkey) {
        Some(pt) => pt,
        None => return false,
    };
    let (rx, ry) = match decompress(r_bytes) {
        Some(pt) => pt,
        None => return false,
    };

    let h_digest = sha512_ram(r_bytes, pubkey, msg);
    let k = reduce_512_mod_l(&h_digest);

    // Negate A -> -A = (-ax, ay) so we compute [s]B + [k](-A)
    let neg_a = Ext {
        x: ax.neg(),
        y: ay,
        z: Fe::ONE,
        t: ax.neg().mul(ay),
    };
    let a2 = neg_a.double().to_proj_niels();
    let mut a_odd = [neg_a.to_proj_niels(); 8];
    let mut cur = neg_a;
    for idx in 1..8 {
        cur = cur.add_proj_niels(a2, false);
        a_odd[idx] = cur.to_proj_niels();
    }

    let mut b_wnaf = [0i16; 255];
    let mut a_wnaf = [0i16; 255];
    let top_b = wnaf_253(&s, 11, &mut b_wnaf);
    let top_a = wnaf_253(&k, 5, &mut a_wnaf);
    let top = top_b.max(top_a);

    let mut acc = Ext::IDENTITY;
    for bit in (0..top).rev() {
        acc = acc.double();
        let da = a_wnaf[bit];
        if da != 0 {
            let idx = ((da.unsigned_abs() as usize) - 1) >> 1;
            acc = acc.add_proj_niels(a_odd[idx], da < 0);
        }
        let db = b_wnaf[bit];
        if db != 0 {
            let e = &ED25519_B_11BIT_51.0[(db.unsigned_abs() - 1) as usize];
            let ypx = Fe([e[0], e[1], e[2], e[3], e[4]]);
            let ymx = Fe([e[5], e[6], e[7], e[8], e[9]]);
            let t2d = Fe([e[10], e[11], e[12], e[13], e[14]]);
            if db < 0 {
                acc = acc.add_affine_niels(ymx, ypx, t2d.neg());
            } else {
                acc = acc.add_affine_niels(ypx, ymx, t2d);
            }
        }
    }

    // Zero-inversion projective check: X == Rx * Z and Y == Ry * Z (mod p)
    !acc.z.is_zero() && acc.x == rx.mul(acc.z) && acc.y == ry.mul(acc.z)
}
