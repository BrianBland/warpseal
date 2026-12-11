//! Single-call NIST P-256 (`secp256r1`) ECDSA signature verification (`u1*G + u2*Q`).
//!
//! Uses `a = -3` Jacobian doubling (`dbl-2001-b`: `3M + 5S`), mixed affine addition
//! (`madd-2007-bl`: `7M + 4S`), `w_G = 11` wNAF over `P256_G_11BIT_64` (~21 additions),
//! odd-only `w_Q = 5` wNAF affine `Q` table `[1Q, 3Q, ..., 15Q]` via 1 SafeGCD batch Z-inv
//! (only 8 points, ~42 additions), and a zero-inversion projective X check (`X == r * Z^2`).
//!
//! On x86-64, dispatches at runtime to a `#[target_feature(enable = "bmi2,adx")]` kernel so
//! portable `-C target-cpu=x86-64-v3` binaries inline every Gueron-Krasnov `mul`/`sqr` op.

use super::{
    field::Fe,
    scalar::Scalar,
    table::P256_G_11BIT_64,
};

#[derive(Clone, Copy)]
struct Jac {
    x: Fe,
    y: Fe,
    z: Fe,
}

impl Jac {
    const INFINITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ZERO,
    };

    #[inline(always)]
    fn is_infinity(&self) -> bool {
        self.z.is_zero()
    }
}

/// Compute `w`-bit wNAF of a 256-bit scalar into `out[0..257]`.
/// Each nonzero entry is odd in `[-(2^(w-1)-1), +(2^(w-1)-1)]`, separated by >= `w - 1` zeros.
#[inline]
fn wnaf_256(s: &[u64; 4], w: usize, out: &mut [i16; 257]) -> usize {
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

    while bit < 257 {
        let cur = (get_bits(bit) & 1) + carry;
        if (cur & 1) == 0 {
            carry = cur >> 1;
            bit += 1;
            continue;
        }
        let window = ((get_bits(bit) & mask) + carry) as i32;
        if window >= half {
            let d = window - full;
            out[bit] = d as i16;
            top = bit + 1;
            carry = 1;
        } else {
            out[bit] = window as i16;
            top = bit + 1;
            carry = 0;
        }
        // Skip ahead by `w` bits (next `w - 1` digits are guaranteed 0)
        // Update carry cleanly across the `w` consumed bits:
        // Since we consumed `w` bits and either subtracted `window` (leaving 0) or added `full - window` (carry = 1 into bit + w),
        // the carry entering `bit + w` is simply `carry`!
        bit += w;
    }
    top
}

macro_rules! impl_verify_kernel {
    ($fn_name:ident, $mul:ident, $sqr:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $fn_name(r: Scalar, s: Scalar, h: Scalar, qx: Fe, qy: Fe) -> bool {
            // Curve equation check: qy^2 == qx^3 - 3*qx + b (mod p)
            let rhs = qx.$sqr().$mul(qx).sub(qx.double().add(qx)).add(Fe::B);
            if qy.$sqr() != rhs {
                return false;
            }

            let dbl = |p: Jac| -> Jac {
                if p.z.is_zero() || p.y.is_zero() {
                    return Jac::INFINITY;
                }
                let delta = p.z.$sqr();
                let gamma = p.y.$sqr();
                let beta = p.x.$mul(gamma);
                let t0 = p.x.sub(delta);
                let t1 = p.x.add(delta);
                let m = t0.$mul(t1);
                let alpha = m.double().add(m);
                let beta2 = beta.double();
                let beta4 = beta2.double();
                let beta8 = beta4.double();
                let x3 = alpha.$sqr().sub(beta8);
                let z3 = p.y.add(p.z).$sqr().sub(gamma).sub(delta);
                let g8 = gamma.$sqr().double().double().double();
                let y3 = alpha.$mul(beta4.sub(x3)).sub(g8);
                Jac { x: x3, y: y3, z: z3 }
            };

            let madd = |p: Jac, x2: Fe, y2: Fe| -> Jac {
                if p.z.is_zero() {
                    return Jac { x: x2, y: y2, z: Fe::ONE };
                }
                let z1z1 = p.z.$sqr();
                let u2 = x2.$mul(z1z1);
                let s2 = y2.$mul(p.z).$mul(z1z1);
                let h = u2.sub(p.x);
                if h.is_zero() {
                    if s2 == p.y {
                        return dbl(p);
                    } else {
                        return Jac::INFINITY;
                    }
                }
                let hh = h.$sqr();
                let i = hh.double().double();
                let j = h.$mul(i);
                let rr = s2.sub(p.y).double();
                let v = p.x.$mul(i);
                let x3 = rr.$sqr().sub(j).sub(v.double());
                let y1j = p.y.$mul(j);
                let y3 = rr.$mul(v.sub(x3)).sub(y1j.double());
                let z3 = p.z.add(h).$sqr().sub(z1z1).sub(hh);
                Jac { x: x3, y: y3, z: z3 }
            };

            // Odd-only Q table [1Q, 3Q, 5Q, 7Q, 9Q, 11Q, 13Q, 15Q] (only 8 points!)
            // First compute 2Q, convert 2Q to affine with 1 inv (Wait: batch-invert 2Q + 7 adds together?
            // Even simpler: compute 2Q in Jacobian, batch invert [Z(2Q), ...] in two steps? No:
            // use affine 2Q via `2Q` + 7 `madd` -> or use 8-entry Jacobian `add` with `2Q`?
            // Wait: 1 add_jac(2Q) is 11M+5S, whereas batch-inverting 8 Zs via 1 SafeGCD after computing
            // 2Q + [3Q, 5Q, ..., 15Q] using Jacobian add is 7*(11M+5S) = 77M+35S vs 15*(7M+4S) = 105M+60S!
            // That saves 28M + 25S + 7 Z-muls right off the top!)
            let add_jac = |p1: Jac, p2: Jac| -> Jac {
                let z1z1 = p1.z.$sqr();
                let z2z2 = p2.z.$sqr();
                let u1 = p1.x.$mul(z2z2);
                let u2 = p2.x.$mul(z1z1);
                let s1 = p1.y.$mul(p2.z).$mul(z2z2);
                let s2 = p2.y.$mul(p1.z).$mul(z1z1);
                let h = u2.sub(u1);
                let i = h.double().$sqr();
                let j = h.$mul(i);
                let rr = s2.sub(s1).double();
                let v = u1.$mul(i);
                let x3 = rr.$sqr().sub(j).sub(v.double());
                let y3 = rr.$mul(v.sub(x3)).sub(s1.$mul(j).double());
                let z3 = p1.z.add(p2.z).$sqr().sub(z1z1).sub(z2z2).$mul(h);
                Jac { x: x3, y: y3, z: z3 }
            };

            let w = s.invert();
            let u1 = h.mul(w);
            let u2 = r.mul(w);

            let q1 = Jac { x: qx, y: qy, z: Fe::ONE };
            let q2 = dbl(q1);
            let mut jx = [Fe::ZERO; 8];
            let mut jy = [Fe::ZERO; 8];
            let mut jz = [Fe::ONE; 8];
            jx[0] = qx;
            jy[0] = qy;
            jz[0] = Fe::ONE;
            let mut cur = q1;
            for k in 1..8 {
                cur = add_jac(cur, q2);
                jx[k] = cur.x;
                jy[k] = cur.y;
                jz[k] = cur.z;
            }
            let mut pref = [Fe::ONE; 8];
            for k in 1..8 {
                pref[k] = pref[k - 1].$mul(jz[k]);
            }
            let mut inv_all = pref[7].invert();
            let mut q_odd = [(Fe::ZERO, Fe::ZERO); 8];
            q_odd[0] = (qx, qy);
            for k in (1..8).rev() {
                let zi = inv_all.$mul(pref[k - 1]);
                inv_all = inv_all.$mul(jz[k]);
                let zi2 = zi.$sqr();
                let zi3 = zi2.$mul(zi);
                q_odd[k] = (jx[k].$mul(zi2), jy[k].$mul(zi3));
            }

            let mut g_wnaf = [0i16; 257];
            let mut q_wnaf = [0i16; 257];
            let top_g = wnaf_256(&u1.0, 11, &mut g_wnaf);
            let top_q = wnaf_256(&u2.0, 5, &mut q_wnaf);
            let top = top_g.max(top_q);

            let mut acc = Jac::INFINITY;
            for bit in (0..top).rev() {
                if !acc.is_infinity() {
                    acc = dbl(acc);
                }
                let dq = q_wnaf[bit];
                if dq != 0 {
                    let (px, py) = q_odd[((dq.unsigned_abs() as usize) - 1) >> 1];
                    let py = if dq < 0 { py.neg() } else { py };
                    acc = madd(acc, px, py);
                }
                let dg = g_wnaf[bit];
                if dg != 0 {
                    let (gx, gy) = P256_G_11BIT_64.0[(dg.unsigned_abs() - 1) as usize];
                    let py = if dg < 0 { Fe(gy).neg() } else { Fe(gy) };
                    acc = madd(acc, Fe(gx), py);
                }
            }

            if acc.is_infinity() {
                return false;
            }

            let z2 = acc.z.$sqr();
            let r_fe = Fe::to_mont(r.0);
            if acc.x == r_fe.$mul(z2) {
                return true;
            }
            if let Some(r_plus_n) = r.add_n_if_lt_p() {
                let rpn_fe = Fe::to_mont(r_plus_n);
                if acc.x == rpn_fe.$mul(z2) {
                    return true;
                }
            }
            false
        }
    };
}

impl_verify_kernel!(verify_ecdsa_portable, mul, sqr);

#[cfg(target_arch = "x86_64")]
impl_verify_kernel!(
    verify_ecdsa_bmi2_adx,
    mul_bmi2,
    sqr_bmi2,
    #[target_feature(enable = "bmi2,adx")]
);

/// Verify a single NIST P-256 ECDSA signature (`u1*G + u2*Q` with projective X check).
pub(crate) fn verify_ecdsa(msg_hash: &[u8; 32], sig: &[u8; 64], pubkey: &[u8; 64]) -> bool {
    let r = match Scalar::from_be_bytes_nonzero(sig[0..32].try_into().unwrap()) {
        Some(v) => v,
        None => return false,
    };
    let s = match Scalar::from_be_bytes_nonzero(sig[32..64].try_into().unwrap()) {
        Some(v) => v,
        None => return false,
    };
    let qx = match Fe::from_be_bytes(pubkey[0..32].try_into().unwrap()) {
        Some(v) => v,
        None => return false,
    };
    let qy = match Fe::from_be_bytes(pubkey[32..64].try_into().unwrap()) {
        Some(v) => v,
        None => return false,
    };
    let h = Scalar::from_be_bytes_reduced(msg_hash);

    #[cfg(target_arch = "x86_64")]
    {
        if super::field::has_bmi2_adx() {
            return unsafe { verify_ecdsa_bmi2_adx(r, s, h, qx, qy) };
        }
    }
    unsafe { verify_ecdsa_portable(r, s, h, qx, qy) }
}
