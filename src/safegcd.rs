//! Variable-time Bernstein-Yang SafeGCD modular inversion (`modinv64_divsteps_62_var`).
//!
//! Direct port of Bitcoin Core `libsecp256k1`'s `modinv64_impl.h` (signed 5x62-bit limbs,
//! `ctz` zero-skipping, 5-bit `inv256` lookup table clearing up to 6 low bits per multiply).
//! Only for public inputs (`r^-1 mod n` and `Z^-1 mod p` in `ecrecover`).

use crate::secp256k1::{field::P, scalar::N};

const LIMB_BITS: u32 = 62;
const LIMB_MASK: u64 = (1u64 << LIMB_BITS) - 1;
const LIMB_MASK_I64: i64 = LIMB_MASK as i64;

#[derive(Clone, Copy)]
struct Signed62([i64; 5]);

#[derive(Clone, Copy)]
struct Trans2x2 {
    u: i64,
    v: i64,
    q: i64,
    r: i64,
}

#[derive(Clone, Copy)]
pub(crate) struct ModInfo {
    modulus: Signed62,
    modulus_inv62: u64,
}

impl ModInfo {
    pub(crate) const fn new(m: [u64; 4]) -> Self {
        Self {
            modulus: to_signed62(m),
            modulus_inv62: inv62(m[0]),
        }
    }
}

const fn to_signed62(w: [u64; 4]) -> Signed62 {
    Signed62([
        (w[0] & LIMB_MASK) as i64,
        (((w[0] >> 62) | (w[1] << 2)) & LIMB_MASK) as i64,
        (((w[1] >> 60) | (w[2] << 4)) & LIMB_MASK) as i64,
        (((w[2] >> 58) | (w[3] << 6)) & LIMB_MASK) as i64,
        (w[3] >> 56) as i64,
    ])
}

const fn from_signed62(s: Signed62) -> [u64; 4] {
    let v = [
        s.0[0] as u64,
        s.0[1] as u64,
        s.0[2] as u64,
        s.0[3] as u64,
        s.0[4] as u64,
    ];
    [
        v[0] | (v[1] << 62),
        (v[1] >> 2) | (v[2] << 60),
        (v[2] >> 4) | (v[3] << 58),
        (v[3] >> 6) | (v[4] << 56),
    ]
}

const fn inv62(m0: u64) -> u64 {
    let mut inv = 1u64;
    let mut i = 0;
    while i < 6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(m0.wrapping_mul(inv)));
        i += 1;
    }
    inv & LIMB_MASK
}

const MODINFO_P: ModInfo = ModInfo {
    modulus: to_signed62(P),
    modulus_inv62: inv62(P[0]),
};

const MODINFO_N: ModInfo = ModInfo {
    modulus: to_signed62(N),
    modulus_inv62: inv62(N[0]),
};

/// `inv256[i] = -(2*i + 1)^(-1) mod 256` (exact libsecp256k1 table).
static INV256: [u8; 128] = {
    let mut tbl = [0u8; 128];
    let mut i = 0usize;
    while i < 128 {
        let m = (2 * i + 1) as u8;
        let mut inv = 1u8;
        let mut k = 0;
        while k < 4 {
            inv = inv.wrapping_mul(2u8.wrapping_sub(m.wrapping_mul(inv)));
            k += 1;
        }
        tbl[i] = inv;
        i += 1;
    }
    tbl
};

/// Variable-time 62-divstep inner loop (`libsecp256k1` `secp256k1_modinv64_divsteps_62_var`).
#[inline(always)]
fn divsteps_62_var(mut eta: i64, mut f: u64, mut g: u64) -> (i64, Trans2x2) {
    let (mut u, mut v, mut q, mut r): (u64, u64, u64, u64) = (1, 0, 0, 1);
    let mut i: i32 = 62;

    loop {
        let mut zeros = g.trailing_zeros() as i32;
        if zeros > i {
            zeros = i;
        }
        g >>= zeros;
        u <<= zeros;
        v <<= zeros;
        eta -= zeros as i64;
        i -= zeros;
        if i == 0 {
            break;
        }
        if eta < 0 {
            eta = -eta;
            let tmp = f;
            f = g;
            g = tmp.wrapping_neg();
            let tu = u;
            u = q;
            q = tu.wrapping_neg();
            let tv = v;
            v = r;
            r = tv.wrapping_neg();
            let limit = if eta + 1 > i as i64 {
                i
            } else {
                (eta + 1) as i32
            };
            let m = (u64::MAX >> (64 - limit)) & 63;
            let w = (g.wrapping_mul(INV256[((f >> 1) & 127) as usize] as u64)).wrapping_neg() & m;
            g = g.wrapping_add(f.wrapping_mul(w));
            q = q.wrapping_add(u.wrapping_mul(w));
            r = r.wrapping_add(v.wrapping_mul(w));
        } else {
            let limit = if eta + 1 > i as i64 {
                i
            } else {
                (eta + 1) as i32
            };
            let m = (u64::MAX >> (64 - limit)) & 63;
            let w = (g.wrapping_mul(INV256[((f >> 1) & 127) as usize] as u64)).wrapping_neg() & m;
            g = g.wrapping_add(f.wrapping_mul(w));
            q = q.wrapping_add(u.wrapping_mul(w));
            r = r.wrapping_add(v.wrapping_mul(w));
        }
    }

    (
        eta,
        Trans2x2 {
            u: u as i64,
            v: v as i64,
            q: q as i64,
            r: r as i64,
        },
    )
}

#[inline(always)]
fn update_de_62(d: &mut Signed62, e: &mut Signed62, t: Trans2x2, modinfo: &ModInfo) {
    let u = t.u as i128;
    let v = t.v as i128;
    let q = t.q as i128;
    let r = t.r as i128;

    let mut md = (t.u & (d.0[4] >> 63)) + (t.v & (e.0[4] >> 63));
    let mut me = (t.q & (d.0[4] >> 63)) + (t.r & (e.0[4] >> 63));

    let mut cd = u * (d.0[0] as i128) + v * (e.0[0] as i128);
    let mut ce = q * (d.0[0] as i128) + r * (e.0[0] as i128);

    md -= ((modinfo.modulus_inv62.wrapping_mul(cd as u64) as i64) + md) & LIMB_MASK_I64;
    me -= ((modinfo.modulus_inv62.wrapping_mul(ce as u64) as i64) + me) & LIMB_MASK_I64;

    let m = &modinfo.modulus.0;
    cd += (m[0] as i128) * (md as i128);
    ce += (m[0] as i128) * (me as i128);
    cd >>= LIMB_BITS;
    ce >>= LIMB_BITS;

    for i in 1..5 {
        cd += u * (d.0[i] as i128) + v * (e.0[i] as i128) + (m[i] as i128) * (md as i128);
        ce += q * (d.0[i] as i128) + r * (e.0[i] as i128) + (m[i] as i128) * (me as i128);
        d.0[i - 1] = (cd as i64) & LIMB_MASK_I64;
        e.0[i - 1] = (ce as i64) & LIMB_MASK_I64;
        cd >>= LIMB_BITS;
        ce >>= LIMB_BITS;
    }
    d.0[4] = cd as i64;
    e.0[4] = ce as i64;
}

#[inline(always)]
fn update_fg_62_var(len: usize, f: &mut Signed62, g: &mut Signed62, t: Trans2x2) {
    let u = t.u as i128;
    let v = t.v as i128;
    let q = t.q as i128;
    let r = t.r as i128;

    let mut cf = u * (f.0[0] as i128) + v * (g.0[0] as i128);
    let mut cg = q * (f.0[0] as i128) + r * (g.0[0] as i128);
    cf >>= LIMB_BITS;
    cg >>= LIMB_BITS;

    for i in 1..len {
        cf += u * (f.0[i] as i128) + v * (g.0[i] as i128);
        cg += q * (f.0[i] as i128) + r * (g.0[i] as i128);
        f.0[i - 1] = (cf as i64) & LIMB_MASK_I64;
        g.0[i - 1] = (cg as i64) & LIMB_MASK_I64;
        cf >>= LIMB_BITS;
        cg >>= LIMB_BITS;
    }
    f.0[len - 1] = cf as i64;
    g.0[len - 1] = cg as i64;
}

#[inline(always)]
fn normalize_62(r: &mut Signed62, sign: i64, modinfo: &ModInfo) {
    let mut r0 = r.0[0];
    let mut r1 = r.0[1];
    let mut r2 = r.0[2];
    let mut r3 = r.0[3];
    let mut r4 = r.0[4];

    let mut cond_add = r4 >> 63;
    let m = &modinfo.modulus.0;
    r0 += m[0] & cond_add;
    r1 += m[1] & cond_add;
    r2 += m[2] & cond_add;
    r3 += m[3] & cond_add;
    r4 += m[4] & cond_add;

    let cond_negate = sign >> 63;
    r0 = (r0 ^ cond_negate) - cond_negate;
    r1 = (r1 ^ cond_negate) - cond_negate;
    r2 = (r2 ^ cond_negate) - cond_negate;
    r3 = (r3 ^ cond_negate) - cond_negate;
    r4 = (r4 ^ cond_negate) - cond_negate;

    r1 += r0 >> LIMB_BITS;
    r0 &= LIMB_MASK_I64;
    r2 += r1 >> LIMB_BITS;
    r1 &= LIMB_MASK_I64;
    r3 += r2 >> LIMB_BITS;
    r2 &= LIMB_MASK_I64;
    r4 += r3 >> LIMB_BITS;
    r3 &= LIMB_MASK_I64;

    cond_add = r4 >> 63;
    r0 += m[0] & cond_add;
    r1 += m[1] & cond_add;
    r2 += m[2] & cond_add;
    r3 += m[3] & cond_add;
    r4 += m[4] & cond_add;

    r1 += r0 >> LIMB_BITS;
    r0 &= LIMB_MASK_I64;
    r2 += r1 >> LIMB_BITS;
    r1 &= LIMB_MASK_I64;
    r3 += r2 >> LIMB_BITS;
    r2 &= LIMB_MASK_I64;
    r4 += r3 >> LIMB_BITS;
    r3 &= LIMB_MASK_I64;

    r.0 = [r0, r1, r2, r3, r4];
}

#[inline]
pub(crate) fn invert_var(x: [u64; 4], modinfo: &ModInfo) -> [u64; 4] {
    if (x[0] | x[1] | x[2] | x[3]) == 0 {
        return [0; 4];
    }
    let mut d = Signed62([0; 5]);
    let mut e = Signed62([1, 0, 0, 0, 0]);
    let mut f = modinfo.modulus;
    let mut g = to_signed62(x);
    let mut eta: i64 = -1;
    let mut len: usize = 5;

    loop {
        let (new_eta, t) = divsteps_62_var(eta, f.0[0] as u64, g.0[0] as u64);
        eta = new_eta;
        update_de_62(&mut d, &mut e, t, modinfo);
        update_fg_62_var(len, &mut f, &mut g, t);
        if g.0[0] == 0 {
            let mut cond = 0i64;
            for j in 1..len {
                cond |= g.0[j];
            }
            if cond == 0 {
                break;
            }
        }
        while len > 1 {
            let fn_limb = f.0[len - 1];
            let gn_limb = g.0[len - 1];
            let cond = (fn_limb ^ (fn_limb >> 63)) | (gn_limb ^ (gn_limb >> 63));
            if cond != 0 {
                break;
            }
            f.0[len - 2] += fn_limb << LIMB_BITS;
            g.0[len - 2] += gn_limb << LIMB_BITS;
            len -= 1;
        }
    }

    normalize_62(&mut d, f.0[len - 1], modinfo);
    from_signed62(d)
}

#[inline]
pub fn invert_mod_p(x: [u64; 4]) -> [u64; 4] {
    invert_var(x, &MODINFO_P)
}

#[inline]
pub fn invert_mod_n(x: [u64; 4]) -> [u64; 4] {
    invert_var(x, &MODINFO_N)
}
