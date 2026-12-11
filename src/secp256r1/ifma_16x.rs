//! 16-way (`2x8` interleaved) AVX-512 IFMA batched NIST P-256 (`secp256r1`) ECDSA verification.
//!
//! Represents `F_p` elements in 5x52-bit Montgomery form (`R = 2^260`) packed across two
//! interleaved 8-lane `zmm` streams (`Fe16 = (Fe8, Fe8)`), hiding `vpmadd52` latency on Zen 5's
//! dual 512-bit IFMA pipes.
//!
//! Key properties:
//! - Sparse P-256 Montgomery reduction (`-p^-1 = 1 mod 2^52`, `p2 = 0`, `p3 = 2^36`): only
//!   20 `vpmadd52` instructions for the entire 512->260-bit reduction (50+20 = 70 for `mul`,
//!   30+20 = 50 for `sqr`), self-bounding outputs strictly `< 2*p` with zero conditional sub.
//! - Zero-inversion projective final check (`X == r * Z^2 mod p`), zero `sqrt`, zero `Keccak`.
//! - 100% branchless AVX-512 masks for `Q`-table select (`w_Q = 5`), `vpgatherqq` for `G`
//!   (`w_G = 11`, 80 KiB `P256_G_11BIT_52`) with 1-window-ahead L1D prefetching, and branchless
//!   Booth recoding.

#![cfg(target_arch = "x86_64")]
#![allow(clippy::too_many_arguments, dead_code)]

use core::arch::x86_64::*;
use core::mem::MaybeUninit;

use super::{
    field::{invert_raw_mod_p, P},
    scalar::{Scalar, N, P_MINUS_N},
    table::P256_G_11BIT_52,
};

const MASK52: u64 = (1u64 << 52) - 1;
const MASK48: u64 = (1u64 << 48) - 1;

// P-256 prime p = 2^256 - 2^224 + 2^192 + 2^96 - 1 in 5x52 limbs:
const P52: [u64; 5] = [
    0x000F_FFFF_FFFF_FFFF, // 2^52 - 1
    0x0000_0FFF_FFFF_FFFF, // 2^44 - 1
    0x0000_0000_0000_0000, // 0
    0x0000_0010_0000_0000, // 2^36
    0x0000_FFFF_FFFF_0000, // 2^48 - 2^16
];

// Redundant 2*P: low limbs can subtract any normalized digit without borrow.
// At b = 2*P - 1 the top needs a carry from below, so subtract it last.
const TWO_P: [u64; 5] = [
    0x001F_FFFF_FFFF_FFFE,
    0x0010_1FFF_FFFF_FFFE,
    0x000F_FFFF_FFFF_FFFF,
    0x0010_001F_FFFF_FFFF,
    0x0001_FFFF_FFFD_FFFF,
];

// Redundant 4*P for two subtrahends < 2*P. Again, subtract the top last.
const FOUR_P: [u64; 5] = [
    0x003F_FFFF_FFFF_FFFC,
    0x0020_3FFF_FFFF_FFFC,
    0x001F_FFFF_FFFF_FFFE,
    0x0020_003F_FFFF_FFFE,
    0x0003_FFFF_FFFB_FFFE,
];

// 2^256 - P in 5x52 limbs (all positive!) for branchless fold_256(x) -> < 1.01*P:
const C256: [u64; 5] = [
    0x0000_0000_0000_0001,
    0x000F_F000_0000_0000,
    0x000F_FFFF_FFFF_FFFF,
    0x000F_FFEF_FFFF_FFFF,
    0x0000_0000_0000_FFFF,
];

// R260 = 2^260 mod P in 5x52 limbs (Montgomery ONE)
const R260_52: [u64; 5] = [
    0x0000_0000_0000_0010,
    0x000F_0000_0000_0000,
    0x000F_FFFF_FFFF_FFFF,
    0x000F_FEFF_FFFF_FFFF,
    0x0000_0000_000F_FFFF,
];

// R260^2 mod P in 5x52 limbs (for to_mont: a * R260^2 * R260^-1 = a * R260)
const R260_SQ_52: [u64; 5] = [
    0x0000_0000_0000_0300,
    0x000F_FFFF_FFF0_0000,
    0x000F_FFFE_FFFF_FFFB,
    0x000F_DFFF_FFFF_FFFF,
    0x0000_0000_04FF_FFFF,
];

// B * R260 mod P in 5x52 limbs (curve constant b in Montgomery form)
const B_MONT_52: [u64; 5] = [
    0x000D_F622_9C4B_DDFD,
    0x000C_A884_3090_D89C,
    0x0002_12ED_6ACF_005C,
    0x0008_3415_A220_ABF7,
    0x0000_C300_61DD_4874,
];

/// 8-way `F_p` element in 5x52 Montgomery form (`R = 2^260`), one lane per 64-bit ZMM element.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Fe8 {
    l: [__m512i; 5],
}

impl Fe8 {
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn zero() -> Self {
        let z = _mm512_setzero_si512();
        Self { l: [z; 5] }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn from_const(c: [u64; 5]) -> Self {
        Self {
            l: [
                _mm512_set1_epi64(c[0] as i64),
                _mm512_set1_epi64(c[1] as i64),
                _mm512_set1_epi64(c[2] as i64),
                _mm512_set1_epi64(c[3] as i64),
                _mm512_set1_epi64(c[4] as i64),
            ],
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn one() -> Self {
        Self::from_const(R260_52)
    }

    /// Pack 8 raw 4x64 integers into 5x52 limbs (not yet Montgomery).
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn from_8x4u64(vals: &[[u64; 4]; 8]) -> Self {
        let mut l0 = [0u64; 8];
        let mut l1 = [0u64; 8];
        let mut l2 = [0u64; 8];
        let mut l3 = [0u64; 8];
        let mut l4 = [0u64; 8];
        for i in 0..8 {
            let w = vals[i];
            l0[i] = w[0] & MASK52;
            l1[i] = ((w[0] >> 52) | (w[1] << 12)) & MASK52;
            l2[i] = ((w[1] >> 40) | (w[2] << 24)) & MASK52;
            l3[i] = ((w[2] >> 28) | (w[3] << 36)) & MASK52;
            l4[i] = w[3] >> 16;
        }
        Self {
            l: [
                _mm512_loadu_si512(l0.as_ptr() as *const _),
                _mm512_loadu_si512(l1.as_ptr() as *const _),
                _mm512_loadu_si512(l2.as_ptr() as *const _),
                _mm512_loadu_si512(l3.as_ptr() as *const _),
                _mm512_loadu_si512(l4.as_ptr() as *const _),
            ],
        }
    }

    /// Unpack 8 lanes into canonical `[0, p)` 4x64 integers (still in whatever domain `self` is in).
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn to_8x4u64_canonical(self) -> [[u64; 4]; 8] {
        let n = self.fold_256();
        let mut l0 = [0u64; 8];
        let mut l1 = [0u64; 8];
        let mut l2 = [0u64; 8];
        let mut l3 = [0u64; 8];
        let mut l4 = [0u64; 8];
        _mm512_storeu_si512(l0.as_mut_ptr() as *mut _, n.l[0]);
        _mm512_storeu_si512(l1.as_mut_ptr() as *mut _, n.l[1]);
        _mm512_storeu_si512(l2.as_mut_ptr() as *mut _, n.l[2]);
        _mm512_storeu_si512(l3.as_mut_ptr() as *mut _, n.l[3]);
        _mm512_storeu_si512(l4.as_mut_ptr() as *mut _, n.l[4]);
        let mut out = [[0u64; 4]; 8];
        for i in 0..8 {
            let mut w0 = l0[i] | (l1[i] << 52);
            let mut w1 = (l1[i] >> 12) | (l2[i] << 40);
            let mut w2 = (l2[i] >> 24) | (l3[i] << 28);
            let mut w3 = (l3[i] >> 36) | (l4[i] << 16);
            let mut top = l4[i] >> 48;
            // At most 2 subtractions of P to guarantee [0, P)
            for _ in 0..2 {
                let (d0, b0) = w0.overflowing_sub(P[0]);
                let (d1, b1a) = w1.overflowing_sub(P[1]);
                let (d1, b1b) = d1.overflowing_sub(b0 as u64);
                let b1 = b1a || b1b;
                let (d2, b2a) = w2.overflowing_sub(P[2]);
                let (d2, b2b) = d2.overflowing_sub(b1 as u64);
                let b2 = b2a || b2b;
                let (d3, b3a) = w3.overflowing_sub(P[3]);
                let (d3, b3b) = d3.overflowing_sub(b2 as u64);
                let b3 = b3a || b3b;
                if top > 0 || !b3 {
                    if b3 {
                        top -= 1;
                    }
                    w0 = d0;
                    w1 = d1;
                    w2 = d2;
                    w3 = d3;
                }
            }
            out[i] = [w0, w1, w2, w3];
        }
        out
    }

    /// Carry-propagate limbs 0..4 into `[0, 2^52)`, leaving top limb in `l[4]`.
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn carry_norm(mut self) -> Self {
        let m52 = _mm512_set1_epi64(MASK52 as i64);
        let c0 = _mm512_srli_epi64::<52>(self.l[0]);
        self.l[0] = _mm512_and_si512(self.l[0], m52);
        self.l[1] = _mm512_add_epi64(self.l[1], c0);
        let c1 = _mm512_srli_epi64::<52>(self.l[1]);
        self.l[1] = _mm512_and_si512(self.l[1], m52);
        self.l[2] = _mm512_add_epi64(self.l[2], c1);
        let c2 = _mm512_srli_epi64::<52>(self.l[2]);
        self.l[2] = _mm512_and_si512(self.l[2], m52);
        self.l[3] = _mm512_add_epi64(self.l[3], c2);
        let c3 = _mm512_srli_epi64::<52>(self.l[3]);
        self.l[3] = _mm512_and_si512(self.l[3], m52);
        self.l[4] = _mm512_add_epi64(self.l[4], c3);
        self
    }

    /// Branchless zero-IFMA fold of any `x < 2^260` down to `< 1.01 * P` using pure shifts/adds
    /// for `q * (2^256 - P)`:
    ///   `C256 = [1, 2^52 - 2^44, 2^52 - 1, 2^52 - 2^36 - 1, 2^16 - 1]` (all non-negative!).
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn fold_256(self) -> Self {
        self.carry_norm().fold_normalized()
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn fold_normalized(self) -> Self {
        let mut s = self;
        let m48 = _mm512_set1_epi64(MASK48 as i64);
        let q = _mm512_srli_epi64::<48>(s.l[4]);
        s.l[4] = _mm512_and_si512(s.l[4], m48);
        let q52 = _mm512_slli_epi64::<52>(q);
        let q44 = _mm512_slli_epi64::<44>(q);
        let q36 = _mm512_slli_epi64::<36>(q);
        let q16 = _mm512_slli_epi64::<16>(q);
        let q52_m_q = _mm512_sub_epi64(q52, q);
        s.l[0] = _mm512_add_epi64(s.l[0], q);
        s.l[1] = _mm512_add_epi64(s.l[1], _mm512_sub_epi64(q52, q44));
        s.l[2] = _mm512_add_epi64(s.l[2], q52_m_q);
        s.l[3] = _mm512_add_epi64(s.l[3], _mm512_sub_epi64(q52_m_q, q36));
        s.l[4] = _mm512_add_epi64(s.l[4], _mm512_sub_epi64(q16, q));
        s.carry_norm()
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn add(self, rhs: Self) -> Self {
        Self {
            l: [
                _mm512_add_epi64(self.l[0], rhs.l[0]),
                _mm512_add_epi64(self.l[1], rhs.l[1]),
                _mm512_add_epi64(self.l[2], rhs.l[2]),
                _mm512_add_epi64(self.l[3], rhs.l[3]),
                _mm512_add_epi64(self.l[4], rhs.l[4]),
            ],
        }
        .carry_norm()
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn dbl(self) -> Self {
        Self {
            l: [
                _mm512_slli_epi64::<1>(self.l[0]),
                _mm512_slli_epi64::<1>(self.l[1]),
                _mm512_slli_epi64::<1>(self.l[2]),
                _mm512_slli_epi64::<1>(self.l[3]),
                _mm512_slli_epi64::<1>(self.l[4]),
            ],
        }
        .carry_norm()
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn shl<const K: u32>(self) -> Self {
        Self {
            l: [
                _mm512_slli_epi64::<K>(self.l[0]),
                _mm512_slli_epi64::<K>(self.l[1]),
                _mm512_slli_epi64::<K>(self.l[2]),
                _mm512_slli_epi64::<K>(self.l[3]),
                _mm512_slli_epi64::<K>(self.l[4]),
            ],
        }
        .carry_norm()
    }

    /// `a + 2*P - b` (valid for any `b < 2*P`, outputs `< 4*P`).
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn sub(self, rhs: Self) -> Self {
        let mut s = Self {
            l: [
                _mm512_sub_epi64(_mm512_add_epi64(self.l[0], _mm512_set1_epi64(TWO_P[0] as i64)), rhs.l[0]),
                _mm512_sub_epi64(_mm512_add_epi64(self.l[1], _mm512_set1_epi64(TWO_P[1] as i64)), rhs.l[1]),
                _mm512_sub_epi64(_mm512_add_epi64(self.l[2], _mm512_set1_epi64(TWO_P[2] as i64)), rhs.l[2]),
                _mm512_sub_epi64(_mm512_add_epi64(self.l[3], _mm512_set1_epi64(TWO_P[3] as i64)), rhs.l[3]),
                _mm512_add_epi64(self.l[4], _mm512_set1_epi64(TWO_P[4] as i64)),
            ],
        }
        .carry_norm();
        s.l[4] = _mm512_sub_epi64(s.l[4], rhs.l[4]);
        s
    }

    /// `a + 4*P - b - c`, folded to `< 1.01*P` (valid for any `b, c < 2*P`).
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn sub_sub_fold(self, b: Self, c: Self) -> Self {
        let mut s = Self {
            l: [
                _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.l[0], _mm512_set1_epi64(FOUR_P[0] as i64)), b.l[0]), c.l[0]),
                _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.l[1], _mm512_set1_epi64(FOUR_P[1] as i64)), b.l[1]), c.l[1]),
                _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.l[2], _mm512_set1_epi64(FOUR_P[2] as i64)), b.l[2]), c.l[2]),
                _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.l[3], _mm512_set1_epi64(FOUR_P[3] as i64)), b.l[3]), c.l[3]),
                _mm512_add_epi64(self.l[4], _mm512_set1_epi64(FOUR_P[4] as i64)),
            ],
        }
        .carry_norm();
        s.l[4] = _mm512_sub_epi64(s.l[4], b.l[4]);
        s.l[4] = _mm512_sub_epi64(s.l[4], c.l[4]);
        s.fold_normalized()
    }

    /// `2*P - self` (valid for any `self < 2*P`).
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn neg(self) -> Self {
        let mut s = Self {
            l: [
                _mm512_sub_epi64(_mm512_set1_epi64(TWO_P[0] as i64), self.l[0]),
                _mm512_sub_epi64(_mm512_set1_epi64(TWO_P[1] as i64), self.l[1]),
                _mm512_sub_epi64(_mm512_set1_epi64(TWO_P[2] as i64), self.l[2]),
                _mm512_sub_epi64(_mm512_set1_epi64(TWO_P[3] as i64), self.l[3]),
                _mm512_set1_epi64(TWO_P[4] as i64),
            ],
        }
        .carry_norm();
        s.l[4] = _mm512_sub_epi64(s.l[4], self.l[4]);
        s
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn blend(self, other: Self, mask: __mmask8) -> Self {
        Self {
            l: [
                _mm512_mask_blend_epi64(mask, self.l[0], other.l[0]),
                _mm512_mask_blend_epi64(mask, self.l[1], other.l[1]),
                _mm512_mask_blend_epi64(mask, self.l[2], other.l[2]),
                _mm512_mask_blend_epi64(mask, self.l[3], other.l[3]),
                _mm512_mask_blend_epi64(mask, self.l[4], other.l[4]),
            ],
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn is_zero_mask(self) -> __mmask8 {
        let c = self.fold_256();
        let any = _mm512_or_si512(
            _mm512_or_si512(c.l[0], c.l[1]),
            _mm512_or_si512(_mm512_or_si512(c.l[2], c.l[3]), c.l[4]),
        );
        let z0 = _mm512_cmpeq_epu64_mask(any, _mm512_setzero_si512());
        // Also check c == P exactly (rare, since fold_256 can leave P)
        let e0 = _mm512_cmpeq_epu64_mask(c.l[0], _mm512_set1_epi64(P52[0] as i64));
        let e1 = _mm512_cmpeq_epu64_mask(c.l[1], _mm512_set1_epi64(P52[1] as i64));
        let e2 = _mm512_cmpeq_epu64_mask(c.l[2], _mm512_setzero_si512());
        let e3 = _mm512_cmpeq_epu64_mask(c.l[3], _mm512_set1_epi64(P52[3] as i64));
        let e4 = _mm512_cmpeq_epu64_mask(c.l[4], _mm512_set1_epi64(P52[4] as i64));
        z0 | (e0 & e1 & e2 & e3 & e4)
    }

    /// 5-step sparse P-256 Montgomery reduction from 10-limb accumulator `t[0..10]` -> 5 limbs `< 2*P`.
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn mont_reduce(mut t: [__m512i; 10]) -> Self {
        let m52 = _mm512_set1_epi64(MASK52 as i64);
        let p1 = _mm512_set1_epi64(P52[1] as i64);
        let p4 = _mm512_set1_epi64(P52[4] as i64);

        macro_rules! step {
            ($i:expr) => {{
                let q = _mm512_and_si512(t[$i], m52);
                let carry = _mm512_add_epi64(_mm512_srli_epi64::<52>(t[$i]), q);
                t[$i + 1] = _mm512_add_epi64(t[$i + 1], carry);
                t[$i + 1] = _mm512_madd52lo_epu64(t[$i + 1], q, p1);
                t[$i + 2] = _mm512_madd52hi_epu64(t[$i + 2], q, p1);
                // q * P3 = q * 2^36 -> (q << 36) & MASK52 into t[i+3], q >> 16 into t[i+4]
                let q_lo36 = _mm512_and_si512(_mm512_slli_epi64::<36>(q), m52);
                let q_hi16 = _mm512_srli_epi64::<16>(q);
                t[$i + 3] = _mm512_add_epi64(t[$i + 3], q_lo36);
                t[$i + 4] = _mm512_add_epi64(t[$i + 4], q_hi16);
                t[$i + 4] = _mm512_madd52lo_epu64(t[$i + 4], q, p4);
                t[$i + 5] = _mm512_madd52hi_epu64(t[$i + 5], q, p4);
            }};
        }

        step!(0);
        step!(1);
        step!(2);
        step!(3);
        step!(4);

        Self {
            l: [t[5], t[6], t[7], t[8], t[9]],
        }
        .carry_norm()
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn mul(self, rhs: Self) -> Self {
        let z = _mm512_setzero_si512();
        let mut t = [z; 10];
        let a = self.l;
        let b = rhs.l;

        // 5x5 schoolbook product (50 vpmadd52)
        macro_rules! mac {
            ($i:expr, $j:expr) => {
                t[$i + $j] = _mm512_madd52lo_epu64(t[$i + $j], a[$i], b[$j]);
                t[$i + $j + 1] = _mm512_madd52hi_epu64(t[$i + $j + 1], a[$i], b[$j]);
            };
        }
        mac!(0, 0); mac!(0, 1); mac!(0, 2); mac!(0, 3); mac!(0, 4);
        mac!(1, 0); mac!(1, 1); mac!(1, 2); mac!(1, 3); mac!(1, 4);
        mac!(2, 0); mac!(2, 1); mac!(2, 2); mac!(2, 3); mac!(2, 4);
        mac!(3, 0); mac!(3, 1); mac!(3, 2); mac!(3, 3); mac!(3, 4);
        mac!(4, 0); mac!(4, 1); mac!(4, 2); mac!(4, 3); mac!(4, 4);

        Self::mont_reduce(t)
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn sqr(self) -> Self {
        let z = _mm512_setzero_si512();
        let a = self.l;
        // Accumulate 10 off-diagonal products first, double AFTER vpmadd52 (inputs must stay <= 52 bits!),
        // then add the 5 diagonal squares (total: 15 products = 30 vpmadd52).
        let mut t = [z; 10];
        macro_rules! mac {
            ($k:expr, $x:expr, $y:expr) => {
                t[$k] = _mm512_madd52lo_epu64(t[$k], $x, $y);
                t[$k + 1] = _mm512_madd52hi_epu64(t[$k + 1], $x, $y);
            };
        }
        mac!(1, a[0], a[1]);
        mac!(2, a[0], a[2]);
        mac!(3, a[0], a[3]); mac!(3, a[1], a[2]);
        mac!(4, a[0], a[4]); mac!(4, a[1], a[3]);
        mac!(5, a[1], a[4]); mac!(5, a[2], a[3]);
        mac!(6, a[2], a[4]);
        mac!(7, a[3], a[4]);
        for k in 1..9 {
            t[k] = _mm512_slli_epi64::<1>(t[k]);
        }
        mac!(0, a[0], a[0]);
        mac!(2, a[1], a[1]);
        mac!(4, a[2], a[2]);
        mac!(6, a[3], a[3]);
        mac!(8, a[4], a[4]);

        Self::mont_reduce(t)
    }
}

/// 16-way `2x8` interleaved `F_p` element.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Fe16 {
    a: Fe8,
    b: Fe8,
}

#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
#[inline(never)]
unsafe fn fe16_mul_out(out: &mut MaybeUninit<Fe16>, x: &Fe16, y: &Fe16) {
    let p = out.as_mut_ptr();
    (*p).a = x.a.mul(y.a);
    (*p).b = x.b.mul(y.b);
}

#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
#[inline(never)]
unsafe fn fe16_sqr_out(out: &mut MaybeUninit<Fe16>, x: &Fe16) {
    let p = out.as_mut_ptr();
    (*p).a = x.a.sqr();
    (*p).b = x.b.sqr();
}

impl Fe16 {
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn zero() -> Self {
        Self {
            a: Fe8::zero(),
            b: Fe8::zero(),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn one() -> Self {
        Self {
            a: Fe8::one(),
            b: Fe8::one(),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn mul(&self, rhs: &Self) -> Self {
        let mut out = MaybeUninit::<Self>::uninit();
        fe16_mul_out(&mut out, self, rhs);
        out.assume_init()
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn sqr(&self) -> Self {
        let mut out = MaybeUninit::<Self>::uninit();
        fe16_sqr_out(&mut out, self);
        out.assume_init()
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn add(&self, rhs: &Self) -> Self {
        Self {
            a: self.a.add(rhs.a),
            b: self.b.add(rhs.b),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn sub(&self, rhs: &Self) -> Self {
        Self {
            a: self.a.sub(rhs.a),
            b: self.b.sub(rhs.b),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn sub_sub_fold(&self, x: &Self, y: &Self) -> Self {
        Self {
            a: self.a.sub_sub_fold(x.a, y.a),
            b: self.b.sub_sub_fold(x.b, y.b),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn dbl(&self) -> Self {
        Self {
            a: self.a.dbl(),
            b: self.b.dbl(),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn shl<const K: u32>(&self) -> Self {
        Self {
            a: self.a.shl::<K>(),
            b: self.b.shl::<K>(),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn fold_256(&self) -> Self {
        Self {
            a: self.a.fold_256(),
            b: self.b.fold_256(),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn neg(&self) -> Self {
        Self {
            a: self.a.neg(),
            b: self.b.neg(),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn blend(&self, other: &Self, ma: __mmask8, mb: __mmask8) -> Self {
        Self {
            a: self.a.blend(other.a, ma),
            b: self.b.blend(other.b, mb),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn is_zero_masks(&self) -> (__mmask8, __mmask8) {
        (self.a.is_zero_mask(), self.b.is_zero_mask())
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Jac16 {
    x: Fe16,
    y: Fe16,
    z: Fe16,
}

impl Jac16 {
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn infinity() -> Self {
        Self {
            x: Fe16::zero(),
            y: Fe16::one(),
            z: Fe16::zero(),
        }
    }

    /// 16-way `a = -3` Jacobian doubling (`dbl-2001-b`: 3M + 5S).
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline(never)]
    unsafe fn dbl_inplace(&mut self) {
        let delta = self.z.sqr(); // < 2P
        let gamma = self.y.sqr(); // < 2P
        let beta = self.x.mul(&gamma); // < 2P (actually < 1.25P)
        let t0 = self.x.sub(&delta); // < 4P
        let t1 = self.x.add(&delta); // < 4P
        let m = t0.mul(&t1); // < 2P (actually < 1.1P)
        let alpha = m.dbl().add(&m); // < 3.3P -> fold not needed before sqr (< 4P)!
        let alpha_sq = alpha.sqr(); // < 2P
        let beta4 = beta.shl::<2>().fold_256(); // < 1.01P
        let x3 = alpha_sq.sub_sub_fold(&beta4, &beta4); // < 1.01P
        let ypz = self.y.add(&self.z); // < 4P
        let z3 = ypz.sqr().sub_sub_fold(&gamma, &delta); // < 1.01P
        let g2 = gamma.sqr(); // < 2P
        let g4 = g2.shl::<2>().fold_256(); // < 1.01P
        let bm = beta4.sub(&x3); // < 3.01P
        let y3 = alpha.mul(&bm).sub_sub_fold(&g4, &g4); // < 1.01P

        // Preserve infinity lanes (Z == 0 -> Z3 == 0 automatically since ypz^2 - y^2 - 0 = 0!)
        self.x = x3;
        self.y = y3;
        self.z = z3;
    }

    /// 16-way mixed Jacobian + Affine addition (`madd-2007-bl`: 7M + 4S) with masked skip,
    /// infinity initialization, and rare `H == 0` fallback (doubling / cancellation).
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline(never)]
    unsafe fn add_affine_masked(
        &mut self,
        x2: &Fe16,
        y2: &Fe16,
        active_a: __mmask8,
        active_b: __mmask8,
    ) {
        if (active_a | active_b) == 0 {
            return;
        }
        let (inf_a, inf_b) = self.z.is_zero_masks();
        let z1z1 = self.z.sqr();
        let u2 = x2.mul(&z1z1);
        let z1z1z1 = self.z.mul(&z1z1);
        let s2 = y2.mul(&z1z1z1);
        let h = u2.sub(&self.x); // < 4P
        let r_diff = s2.sub(&self.y); // < 4P

        let (hz_a, hz_b) = h.is_zero_masks();
        let col_a = active_a & !inf_a & hz_a;
        let col_b = active_b & !inf_b & hz_b;

        let hh = h.sqr(); // < 2P
        let i = hh.shl::<2>().fold_256(); // < 1.01P
        let j = h.mul(&i); // < 2P
        let r = r_diff.dbl().fold_256(); // < 1.01P
        let v = self.x.mul(&i); // < 2P
        let v2 = v.dbl().fold_256(); // < 1.01P
        let x3 = r.sqr().sub_sub_fold(&j, &v2); // < 1.01P
        let y1j = self.y.mul(&j); // < 2P
        let y3 = r.mul(&v.sub(&x3)).sub_sub_fold(&y1j, &y1j); // < 1.01P
        let z3 = self.z.add(&h).fold_256().sqr().sub_sub_fold(&z1z1, &hh); // < 1.01P

        // For lanes where self was infinity and active: result is (x2, y2, ONE)
        let init_a = active_a & inf_a;
        let init_b = active_b & inf_b;
        let norm_a = active_a & !inf_a & !col_a;
        let norm_b = active_b & !inf_b & !col_b;

        let one = Fe16::one();
        let mut nx = self.x.blend(&x3, norm_a, norm_b).blend(x2, init_a, init_b);
        let mut ny = self.y.blend(&y3, norm_a, norm_b).blend(y2, init_a, init_b);
        let mut nz = self.z.blend(&z3, norm_a, norm_b).blend(&one, init_a, init_b);

        if (col_a | col_b) != 0 {
            // Rare collision lane (H == 0): if s2 == y1 -> double, else -> infinity
            let (rz_a, rz_b) = r_diff.is_zero_masks();
            let dbl_a = col_a & rz_a;
            let dbl_b = col_b & rz_b;
            let cancel_a = col_a & !rz_a;
            let cancel_b = col_b & !rz_b;
            if (dbl_a | dbl_b) != 0 {
                let mut d = *self;
                d.dbl_inplace();
                nx = nx.blend(&d.x, dbl_a, dbl_b);
                ny = ny.blend(&d.y, dbl_a, dbl_b);
                nz = nz.blend(&d.z, dbl_a, dbl_b);
            }
            if (cancel_a | cancel_b) != 0 {
                let zero = Fe16::zero();
                nx = nx.blend(&zero, cancel_a, cancel_b);
                ny = ny.blend(&one, cancel_a, cancel_b);
                nz = nz.blend(&zero, cancel_a, cancel_b);
            }
        }

        self.x = nx;
        self.y = ny;
        self.z = nz;
    }
}

/// Build 16-way affine Q-table `[1Q..16Q]` using 15 additions + 1 batch inversion across all 240 Zs.
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
#[inline(never)]
unsafe fn build_q_table_x16(qx: &Fe16, qy: &Fe16) -> [(Fe16, Fe16); 16] {
    let mut jx = [Fe16::zero(); 16];
    let mut jy = [Fe16::zero(); 16];
    let mut jz = [Fe16::one(); 16];

    jx[0] = *qx;
    jy[0] = *qy;
    jz[0] = Fe16::one();

    let mut cur = Jac16 {
        x: *qx,
        y: *qy,
        z: Fe16::one(),
    };
    cur.dbl_inplace();
    jx[1] = cur.x;
    jy[1] = cur.y;
    jz[1] = cur.z;

    for i in 2..16 {
        cur.add_affine_masked(qx, qy, 0xFF, 0xFF);
        jx[i] = cur.x;
        jy[i] = cur.y;
        jz[i] = cur.z;
    }

    // Batch invert jz[1..16] across all 16 lanes (240 elements -> 1 single SafeGCD invert_mod_p!)
    let mut pref = [Fe16::one(); 16];
    for i in 1..16 {
        pref[i] = pref[i - 1].mul(&jz[i]);
    }

    // Extract the 16 lane products from pref[15] (in R260 Montgomery domain),
    // convert to raw via mul(1), batch-invert across the 16 lanes with 1 SafeGCD, convert back!
    let mut lane_prod = [[0u64; 4]; 16];
    let one_raw = Fe8 {
        l: [
            _mm512_set1_epi64(1),
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
        ],
    };
    let raw_a = pref[15].a.mul(one_raw).to_8x4u64_canonical();
    let raw_b = pref[15].b.mul(one_raw).to_8x4u64_canonical();
    lane_prod[0..8].copy_from_slice(&raw_a);
    lane_prod[8..16].copy_from_slice(&raw_b);

    // Montgomery batch inversion of 16 raw 4x64 elements modulo P using 1 SafeGCD:
    use super::field::Fe as Fe4;
    let mut spref = [Fe4::ONE; 16];
    let mut sf = [Fe4::ONE; 16];
    for i in 0..16 {
        let f = Fe4::to_mont(lane_prod[i]);
        // Guard zero (possible only for invalid/dummy lanes)
        sf[i] = if f.is_zero() { Fe4::ONE } else { f };
        spref[i] = if i == 0 { sf[0] } else { spref[i - 1].mul(sf[i]) };
    }
    let inv_all_raw = invert_raw_mod_p(spref[15].from_mont());
    let mut sinv = Fe4::to_mont(inv_all_raw);
    let mut lane_inv_raw = [[0u64; 4]; 16];
    for i in (0..16).rev() {
        let inv_i = if i == 0 {
            sinv
        } else {
            sinv.mul(spref[i - 1])
        };
        sinv = sinv.mul(sf[i]);
        lane_inv_raw[i] = inv_i.from_mont();
    }

    // Pack back into Fe16 and convert to R260 Montgomery domain (* R260^2)
    let r260_sq = Fe8::from_const(R260_SQ_52);
    let mut inv_vec = Fe16 {
        a: Fe8::from_8x4u64(&lane_inv_raw[0..8].try_into().unwrap()).mul(r260_sq),
        b: Fe8::from_8x4u64(&lane_inv_raw[8..16].try_into().unwrap()).mul(r260_sq),
    };

    let mut out = [(Fe16::zero(), Fe16::zero()); 16];
    out[0] = (*qx, *qy);
    for i in (1..16).rev() {
        let zi = inv_vec.mul(&pref[i - 1]);
        inv_vec = inv_vec.mul(&jz[i]);
        let zi2 = zi.sqr();
        let zi3 = zi2.mul(&zi);
        out[i] = (jx[i].mul(&zi2), jy[i].mul(&zi3));
    }
    out
}

/// 100% branchless AVX-512 16-entry Q-table select for 16 lanes.
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
#[inline]
unsafe fn select_q16_x16(
    tbl: &[(Fe16, Fe16); 16],
    digs: &[i32; 16],
) -> (Fe16, Fe16, __mmask8, __mmask8) {
    let mut abs_a = [0u64; 8];
    let mut abs_b = [0u64; 8];
    let mut neg_a: u8 = 0;
    let mut neg_b: u8 = 0;
    let mut act_a: u8 = 0;
    let mut act_b: u8 = 0;
    for i in 0..8 {
        let d = digs[i];
        abs_a[i] = d.unsigned_abs() as u64;
        if d != 0 {
            act_a |= 1u8 << i;
        }
        if d < 0 {
            neg_a |= 1u8 << i;
        }
        let d2 = digs[i + 8];
        abs_b[i] = d2.unsigned_abs() as u64;
        if d2 != 0 {
            act_b |= 1u8 << i;
        }
        if d2 < 0 {
            neg_b |= 1u8 << i;
        }
    }
    let idx_a = _mm512_loadu_si512(abs_a.as_ptr() as *const _);
    let idx_b = _mm512_loadu_si512(abs_b.as_ptr() as *const _);

    let mut xa = tbl[0].0.a;
    let mut ya = tbl[0].1.a;
    let mut xb = tbl[0].0.b;
    let mut yb = tbl[0].1.b;
    for k in 1..16usize {
        let vk = _mm512_set1_epi64((k + 1) as i64);
        let ma = _mm512_cmpeq_epi64_mask(idx_a, vk);
        let mb = _mm512_cmpeq_epi64_mask(idx_b, vk);
        xa = xa.blend(tbl[k].0.a, ma);
        ya = ya.blend(tbl[k].1.a, ma);
        xb = xb.blend(tbl[k].0.b, mb);
        yb = yb.blend(tbl[k].1.b, mb);
    }
    let ya_neg = ya.neg();
    let yb_neg = yb.neg();
    ya = ya.blend(ya_neg, neg_a);
    yb = yb.blend(yb_neg, neg_b);

    (Fe16 { a: xa, b: xb }, Fe16 { a: ya, b: yb }, act_a, act_b)
}

/// 100% branchless AVX-512 `vpgatherqq` lookup from `P256_G_11BIT_52` for 8 lanes.
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
#[inline]
unsafe fn gather_g11_half(digs: &[i32; 8]) -> (Fe8, Fe8, __mmask8) {
    let base = P256_G_11BIT_52.0.as_ptr() as *const u64;
    let mut off = [0i64; 8];
    let mut act: u8 = 0;
    let mut neg: u8 = 0;
    for i in 0..8 {
        let d = digs[i];
        let mag = d.unsigned_abs() as i64;
        let idx = (mag - 1).max(0);
        off[i] = idx * 10; // 10 u64s per entry
        if d != 0 {
            act |= 1u8 << i;
        }
        if d < 0 {
            neg |= 1u8 << i;
        }
    }
    let voff = _mm512_loadu_si512(off.as_ptr() as *const _);
    let x = Fe8 {
        l: [
            _mm512_i64gather_epi64::<8>(voff, base.add(0) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(1) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(2) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(3) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(4) as *const _),
        ],
    };
    let mut y = Fe8 {
        l: [
            _mm512_i64gather_epi64::<8>(voff, base.add(5) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(6) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(7) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(8) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(9) as *const _),
        ],
    };
    let y_neg = y.neg();
    y = y.blend(y_neg, neg);
    (x, y, act)
}

#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
#[inline]
unsafe fn prefetch_g11(digs: &[i32; 16]) {
    let base = P256_G_11BIT_52.0.as_ptr() as *const u8;
    for &d in digs {
        if d != 0 {
            let idx = (d.unsigned_abs() - 1) as usize;
            _mm_prefetch::<_MM_HINT_T0>(base.add(idx * 80) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(base.add(idx * 80 + 64) as *const i8);
        }
    }
}

#[inline(always)]
fn booth_digit_branchless(s: &[u64; 4], win: usize, w: usize) -> i32 {
    let shift = win * w;
    let bits: u32 = if shift == 0 {
        ((s[0] << 1) & ((1u64 << (w + 1)) - 1)) as u32
    } else {
        let start = shift - 1;
        let word = start >> 6;
        let bit = start & 63;
        let lo = if word < 4 { s[word] >> bit } else { 0 };
        let hi = if bit > 0 && word + 1 < 4 {
            s[word + 1] << (64 - bit)
        } else {
            0
        };
        ((lo | hi) & ((1u64 << (w + 1)) - 1)) as u32
    };
    let sign = (bits >> w) as i32; // 0 or 1
    let mask = (1u32 << w) - 1;
    let raw = (bits & mask) as i32;
    let pos = (raw + 1) >> 1;
    let neg = -(((1i32 << w) - raw) >> 1);
    let m = -sign; // 0 or -1
    (pos & !m) | (neg & m)
}

/// 16-way AVX-512 IFMA batched NIST P-256 (`secp256r1`) ECDSA verification.
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
pub(crate) unsafe fn verify_batch_16_ifma(
    msgs: &[[u8; 32]; 16],
    sigs: &[[u8; 64]; 16],
    pubkeys: &[[u8; 64]; 16],
) -> [bool; 16] {
    // 1. Parse inputs and validate ranges (r, s in [1, n-1]; qx, qy in [0, p-1])
    let mut valid = [true; 16];
    let mut r_sc = [Scalar::ONE; 16];
    let mut s_sc = [Scalar::ONE; 16];
    let mut h_sc = [Scalar::ZERO; 16];
    let mut qx_raw = [[0u64; 4]; 16];
    let mut qy_raw = [[0u64; 4]; 16];

    // Dummy valid on-curve generator point G for invalid lanes so SIMD table/additions stay well-formed
    const GX_RAW: [u64; 4] = [
        0xF4A1_3945_D898_C296,
        0x7703_7D81_2DEB_33A0,
        0xF8BC_E6E5_63A4_40F2,
        0x6B17_D1F2_E12C_4247,
    ];
    const GY_RAW: [u64; 4] = [
        0xCBB6_4068_37BF_51F5,
        0x2BCE_3357_6B31_5ECE,
        0x8EE7_EB4A_7C0F_9E16,
        0x4FE3_42E2_FE1A_7F9B,
    ];

    for i in 0..16 {
        let rv = Scalar::from_be_bytes_nonzero(sigs[i][0..32].try_into().unwrap());
        let sv = Scalar::from_be_bytes_nonzero(sigs[i][32..64].try_into().unwrap());
        let qx_w = [
            u64::from_be_bytes(pubkeys[i][24..32].try_into().unwrap()),
            u64::from_be_bytes(pubkeys[i][16..24].try_into().unwrap()),
            u64::from_be_bytes(pubkeys[i][8..16].try_into().unwrap()),
            u64::from_be_bytes(pubkeys[i][0..8].try_into().unwrap()),
        ];
        let qy_w = [
            u64::from_be_bytes(pubkeys[i][56..64].try_into().unwrap()),
            u64::from_be_bytes(pubkeys[i][48..56].try_into().unwrap()),
            u64::from_be_bytes(pubkeys[i][40..48].try_into().unwrap()),
            u64::from_be_bytes(pubkeys[i][32..40].try_into().unwrap()),
        ];
        let lt_p = |w: [u64; 4]| -> bool {
            for k in (0..4).rev() {
                if w[k] != P[k] {
                    return w[k] < P[k];
                }
            }
            false
        };
        if let (Some(rv), Some(sv)) = (rv, sv) {
            if lt_p(qx_w) && lt_p(qy_w) {
                r_sc[i] = rv;
                s_sc[i] = sv;
                h_sc[i] = Scalar::from_be_bytes_reduced(&msgs[i]);
                qx_raw[i] = qx_w;
                qy_raw[i] = qy_w;
                continue;
            }
        }
        valid[i] = false;
        qx_raw[i] = GX_RAW;
        qy_raw[i] = GY_RAW;
    }

    // 2. Pack Qx, Qy into 5x52 Montgomery (R260) and check curve equation in 16-way SIMD!
    let r260_sq = Fe16 {
        a: Fe8::from_const(R260_SQ_52),
        b: Fe8::from_const(R260_SQ_52),
    };
    let mut qx = Fe16 {
        a: Fe8::from_8x4u64(&qx_raw[0..8].try_into().unwrap()),
        b: Fe8::from_8x4u64(&qx_raw[8..16].try_into().unwrap()),
    }
    .mul(&r260_sq);
    let mut qy = Fe16 {
        a: Fe8::from_8x4u64(&qy_raw[0..8].try_into().unwrap()),
        b: Fe8::from_8x4u64(&qy_raw[8..16].try_into().unwrap()),
    }
    .mul(&r260_sq);

    // qy^2 - (qx^3 - 3*qx + b) == 0
    let b_mont = Fe16 {
        a: Fe8::from_const(B_MONT_52),
        b: Fe8::from_const(B_MONT_52),
    };
    let lhs = qy.sqr();
    let qx3 = qx.sqr().mul(&qx);
    let rhs = qx3.add(&b_mont).fold_256().sub(&qx.dbl().add(&qx).fold_256());
    let (on_a, on_b) = lhs.sub(&rhs.fold_256()).is_zero_masks();
    let on_curve_bits: u16 = (on_a as u16) | ((on_b as u16) << 8);
    if on_curve_bits != 0xFFFF {
        let mut gx_arr = [GX_RAW; 8];
        let mut gy_arr = [GY_RAW; 8];
        let _ = (&mut gx_arr, &mut gy_arr);
        let g_mont_x = Fe16 {
            a: Fe8::from_8x4u64(&[GX_RAW; 8]),
            b: Fe8::from_8x4u64(&[GX_RAW; 8]),
        }
        .mul(&r260_sq);
        let g_mont_y = Fe16 {
            a: Fe8::from_8x4u64(&[GY_RAW; 8]),
            b: Fe8::from_8x4u64(&[GY_RAW; 8]),
        }
        .mul(&r260_sq);
        let bad_a = !on_a;
        let bad_b = !on_b;
        qx = qx.blend(&g_mont_x, bad_a, bad_b);
        qy = qy.blend(&g_mont_y, bad_a, bad_b);
        for i in 0..16 {
            if (on_curve_bits >> i) & 1 == 0 {
                valid[i] = false;
            }
        }
    }

    // 3. Batch invert s[0..16] mod n (1 single SafeGCD!) and compute u1, u2 + Booth digits
    let mut spref = [Scalar::ONE; 16];
    spref[0] = s_sc[0];
    for i in 1..16 {
        spref[i] = spref[i - 1].mul(s_sc[i]);
    }
    let mut inv_all = spref[15].invert();
    let mut u1 = [[0u64; 4]; 16];
    let mut u2 = [[0u64; 4]; 16];
    for i in (0..16).rev() {
        let w = if i == 0 {
            inv_all
        } else {
            inv_all.mul(spref[i - 1])
        };
        inv_all = inv_all.mul(s_sc[i]);
        u1[i] = h_sc[i].mul(w).0;
        u2[i] = r_sc[i].mul(w).0;
    }

    let mut g_digs = [[0i32; 16]; 24];
    for win in 0..24 {
        for i in 0..16 {
            g_digs[win][i] = booth_digit_branchless(&u1[i], win, 11);
        }
    }
    let mut q_digs = [[0i32; 16]; 52];
    for win in 0..52 {
        for i in 0..16 {
            q_digs[win][i] = booth_digit_branchless(&u2[i], win, 5);
        }
    }

    // 4. Build 16-way affine Q-table [1Q..16Q]
    let q_tbl = build_q_table_x16(&qx, &qy);

    // 5. Main 256-bit double-and-add loop (255 doublings, 52 Q-adds, 24 G-adds)
    let mut acc = Jac16::infinity();
    let mut g_idx = 23usize;
    let mut q_idx = 51usize;
    let mut g_bit = 23 * 11; // 253
    let mut q_bit = 51 * 5; // 255

    prefetch_g11(&g_digs[g_idx]);

    for bit in (0..=255usize).rev() {
        if bit < 255 {
            acc.dbl_inplace();
        }
        if bit == q_bit {
            let (px, py, act_a, act_b) = select_q16_x16(&q_tbl, &q_digs[q_idx]);
            acc.add_affine_masked(&px, &py, act_a, act_b);
            if q_idx > 0 {
                q_idx -= 1;
                q_bit -= 5;
            }
        }
        if bit == g_bit {
            if g_idx > 0 {
                prefetch_g11(&g_digs[g_idx - 1]);
            }
            let (gxa, gya, act_a) = gather_g11_half(g_digs[g_idx][0..8].try_into().unwrap());
            let (gxb, gyb, act_b) = gather_g11_half(g_digs[g_idx][8..16].try_into().unwrap());
            let gx_v = Fe16 { a: gxa, b: gxb };
            let gy_v = Fe16 { a: gya, b: gyb };
            acc.add_affine_masked(&gx_v, &gy_v, act_a, act_b);
            if g_idx > 0 {
                g_idx -= 1;
                g_bit -= 11;
            }
        }
    }

    // 6. Zero-inversion projective check: Z != 0 and (X == r * Z^2 or X == (r + n) * Z^2)
    let (inf_a, inf_b) = acc.z.is_zero_masks();
    let inf_bits: u16 = (inf_a as u16) | ((inf_b as u16) << 8);
    let z2 = acc.z.sqr();

    let mut r_raw = [[0u64; 4]; 16];
    let mut any_overflow_candidate = false;
    for i in 0..16 {
        r_raw[i] = r_sc[i].0;
        if valid[i] && r_sc[i].0[3] == 0 && r_sc[i].0[2] == 0 {
            if r_sc[i].0[1] < P_MINUS_N[1]
                || (r_sc[i].0[1] == P_MINUS_N[1] && r_sc[i].0[0] < P_MINUS_N[0])
            {
                any_overflow_candidate = true;
            }
        }
    }
    let r_mont = Fe16 {
        a: Fe8::from_8x4u64(&r_raw[0..8].try_into().unwrap()),
        b: Fe8::from_8x4u64(&r_raw[8..16].try_into().unwrap()),
    }
    .mul(&r260_sq);
    let rz2 = r_mont.mul(&z2);
    let (eq_a, eq_b) = acc.x.sub(&rz2).is_zero_masks();
    let mut ok_bits: u16 = (eq_a as u16) | ((eq_b as u16) << 8);

    if any_overflow_candidate {
        let mut rpn_raw = [[0u64; 4]; 16];
        let mut cand_mask = 0u16;
        for i in 0..16 {
            if let Some(v) = r_sc[i].add_n_if_lt_p() {
                rpn_raw[i] = v;
                cand_mask |= 1u16 << i;
            } else {
                rpn_raw[i] = N;
            }
        }
        let rpn_mont = Fe16 {
            a: Fe8::from_8x4u64(&rpn_raw[0..8].try_into().unwrap()),
            b: Fe8::from_8x4u64(&rpn_raw[8..16].try_into().unwrap()),
        }
        .mul(&r260_sq);
        let rpnz2 = rpn_mont.mul(&z2);
        let (eq2_a, eq2_b) = acc.x.sub(&rpnz2).is_zero_masks();
        let ok2: u16 = ((eq2_a as u16) | ((eq2_b as u16) << 8)) & cand_mask;
        ok_bits |= ok2;
    }

    let mut out = [false; 16];
    for i in 0..16 {
        out[i] = valid[i] && ((inf_bits >> i) & 1 == 0) && ((ok_bits >> i) & 1 == 1);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subtract_at_redundant_bias_boundary() {
        if crate::secp256k1::has_avx512_ifma() {
            unsafe {
                // Normalized digits of 2p-1. The top digit exceeds TWO_P[4].
                let b = Fe8::from_const([0xffffffffffffd, 0x1fffffffffff, 0, 0x2000000000, 0x1fffffffe0000]);
                let zero = Fe8::zero();
                for r in [zero.sub(b), b.neg()] {
                    assert_eq!(r.to_8x4u64_canonical(), [[1, 0, 0, 0]; 8]);
                }
                assert_eq!(zero.sub_sub_fold(b, b).to_8x4u64_canonical(), [[2, 0, 0, 0]; 8]);
            }
        }
    }
}
