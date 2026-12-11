//! 8-way `zmm` AVX-512 IFMA (`vpmadd52luq`/`vpmadd52huq`, 5x52 limbs) batched `ecrecover`.
//!
//! Processes 8 independent Ethereum `ecrecover` calls completely vertically across the 8
//! 64-bit lanes of AVX-512 `zmm` registers:
//! - 8-way `decompress` (255-squaring `Fe8::sqr` + 13 `Fe8::mul` addition chain)
//! - Montgomery batch `r^-1 mod n` (1 SafeGCD for all 8 signatures)
//! - Divergence-free 8-way GLV 4-stream Booth fixed-window `ecmul` (`w=4` for R, `w=12` for G)
//! - Montgomery batch `Z^-1 mod p` (1 SafeGCD for all 8 signatures)
//! - 8-way AVX-512 Keccak-256 directly to 8 Ethereum addresses

#![cfg(target_arch = "x86_64")]
#![allow(unsafe_op_in_unsafe_fn)]

use crate::keccak::keccak256_64_x8_addresses;
use core::arch::x86_64::*;

use super::{
    ecmul::ecrecover_address,
    field::{BETA, Fe, P},
    safegcd::{invert_mod_n, invert_mod_p},
    scalar::{N, P_MINUS_N, Scalar, SignedHalf},
    table::{G_12BIT_52, G_12BIT_BETA_X52},
};

const M52: u64 = (1u64 << 52) - 1;
const M48: u64 = (1u64 << 48) - 1;
const K: u64 = 0x1000003D1;
const R52: u64 = K << 4; // 2^260 mod p = 16 * K

const P0: u64 = 0xFFFFEFFFFFC2F;
const P1: u64 = 0xFFFFFFFFFFFFF;
const P2: u64 = 0xFFFFFFFFFFFFF;
const P3: u64 = 0xFFFFFFFFFFFFF;
const P4: u64 = 0x0FFFFFFFFFFFF;

#[inline(always)]
const fn fe_to_52(w: [u64; 4]) -> [u64; 5] {
    [
        w[0] & M52,
        ((w[0] >> 52) | (w[1] << 12)) & M52,
        ((w[1] >> 40) | (w[2] << 24)) & M52,
        ((w[2] >> 28) | (w[3] << 36)) & M52,
        w[3] >> 16,
    ]
}

const BETA_52: [u64; 5] = fe_to_52(BETA.0);

#[inline(always)]
fn fe_from_52(mut l: [u64; 5]) -> Fe {
    let top = l[4] >> 48;
    l[4] &= M48;
    let t0 = l[0] as u128 + (top as u128) * (K as u128);
    l[0] = (t0 as u64) & M52;
    let t1 = l[1] as u128 + (t0 >> 52);
    l[1] = (t1 as u64) & M52;
    let t2 = l[2] as u128 + (t1 >> 52);
    l[2] = (t2 as u64) & M52;
    let t3 = l[3] as u128 + (t2 >> 52);
    l[3] = (t3 as u64) & M52;
    l[4] += (t3 >> 52) as u64;
    if l[4] >= (1u64 << 48) {
        let top2 = l[4] >> 48;
        l[4] &= M48;
        let t0 = l[0] + top2 * K;
        l[0] = t0 & M52;
        let t1 = l[1] + (t0 >> 52);
        l[1] = t1 & M52;
        let t2 = l[2] + (t1 >> 52);
        l[2] = t2 & M52;
        let t3 = l[3] + (t2 >> 52);
        l[3] = t3 & M52;
        l[4] += t3 >> 52;
    }
    let w0 = l[0] | (l[1] << 52);
    let w1 = (l[1] >> 12) | (l[2] << 40);
    let w2 = (l[2] >> 24) | (l[3] << 28);
    let w3 = (l[3] >> 36) | (l[4] << 16);
    Fe([w0, w1, w2, w3])
}

/// 8 independent secp256k1 base-field elements stored vertically in 5 `zmm` registers (5x52 limbs).
/// Invariant: every lane satisfies `l0..l3 < 2^52`, `l4 < 2^49`.
#[derive(Clone, Copy)]
pub struct Fe8(pub [__m512i; 5]);

impl Fe8 {
        #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn zero() -> Self {
        let z = _mm512_setzero_si512();
        Self([z, z, z, z, z])
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn one() -> Self {
        let z = _mm512_setzero_si512();
        Self([_mm512_set1_epi64(1), z, z, z, z])
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn splat(v: [u64; 5]) -> Self {
        Self([
            _mm512_set1_epi64(v[0] as i64),
            _mm512_set1_epi64(v[1] as i64),
            _mm512_set1_epi64(v[2] as i64),
            _mm512_set1_epi64(v[3] as i64),
            _mm512_set1_epi64(v[4] as i64),
        ])
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn from_fes(vals: &[Fe; 8]) -> Self {
        let mut l0 = [0i64; 8];
        let mut l1 = [0i64; 8];
        let mut l2 = [0i64; 8];
        let mut l3 = [0i64; 8];
        let mut l4 = [0i64; 8];
        for i in 0..8 {
            let f = fe_to_52(vals[i].0);
            l0[i] = f[0] as i64;
            l1[i] = f[1] as i64;
            l2[i] = f[2] as i64;
            l3[i] = f[3] as i64;
            l4[i] = f[4] as i64;
        }
        Self([
            _mm512_loadu_si512(l0.as_ptr() as *const __m512i),
            _mm512_loadu_si512(l1.as_ptr() as *const __m512i),
            _mm512_loadu_si512(l2.as_ptr() as *const __m512i),
            _mm512_loadu_si512(l3.as_ptr() as *const __m512i),
            _mm512_loadu_si512(l4.as_ptr() as *const __m512i),
        ])
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn to_fes(self) -> [Fe; 8] {
        let mut l0 = [0u64; 8];
        let mut l1 = [0u64; 8];
        let mut l2 = [0u64; 8];
        let mut l3 = [0u64; 8];
        let mut l4 = [0u64; 8];
        _mm512_storeu_si512(l0.as_mut_ptr() as *mut __m512i, self.0[0]);
        _mm512_storeu_si512(l1.as_mut_ptr() as *mut __m512i, self.0[1]);
        _mm512_storeu_si512(l2.as_mut_ptr() as *mut __m512i, self.0[2]);
        _mm512_storeu_si512(l3.as_mut_ptr() as *mut __m512i, self.0[3]);
        _mm512_storeu_si512(l4.as_mut_ptr() as *mut __m512i, self.0[4]);
        let mut out = [Fe::ZERO; 8];
        for i in 0..8 {
            out[i] = fe_from_52([l0[i], l1[i], l2[i], l3[i], l4[i]]);
        }
        out
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn select(self, mask: u8, other: Self) -> Self {
        Self([
            _mm512_mask_mov_epi64(self.0[0], mask, other.0[0]),
            _mm512_mask_mov_epi64(self.0[1], mask, other.0[1]),
            _mm512_mask_mov_epi64(self.0[2], mask, other.0[2]),
            _mm512_mask_mov_epi64(self.0[3], mask, other.0[3]),
            _mm512_mask_mov_epi64(self.0[4], mask, other.0[4]),
        ])
    }

    /// Single-pass reduction for small-multiple limbs (`l4 < 32 * 2^48`).
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn reduce_small(l: [__m512i; 5]) -> Self {
        let m52 = _mm512_set1_epi64(M52 as i64);
        let m48 = _mm512_set1_epi64(M48 as i64);
        let kv = _mm512_set1_epi64(K as i64);

        let top = _mm512_srli_epi64::<48>(l[4]);
        let l4 = _mm512_and_si512(l[4], m48);
        // top < 32 => top * K < 2^38 < 2^52, so madd52lo is exact with zero hi!
        let t0 = _mm512_madd52lo_epu64(l[0], top, kv);

        let r0 = _mm512_and_si512(t0, m52);
        let t1 = _mm512_add_epi64(l[1], _mm512_srli_epi64::<52>(t0));
        let r1 = _mm512_and_si512(t1, m52);
        let t2 = _mm512_add_epi64(l[2], _mm512_srli_epi64::<52>(t1));
        let r2 = _mm512_and_si512(t2, m52);
        let t3 = _mm512_add_epi64(l[3], _mm512_srli_epi64::<52>(t2));
        let r3 = _mm512_and_si512(t3, m52);
        let r4 = _mm512_add_epi64(l4, _mm512_srli_epi64::<52>(t3));
        Self([r0, r1, r2, r3, r4])
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn add(self, rhs: Self) -> Self {
        Self::reduce_small([
            _mm512_add_epi64(self.0[0], rhs.0[0]),
            _mm512_add_epi64(self.0[1], rhs.0[1]),
            _mm512_add_epi64(self.0[2], rhs.0[2]),
            _mm512_add_epi64(self.0[3], rhs.0[3]),
            _mm512_add_epi64(self.0[4], rhs.0[4]),
        ])
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn dbl(self) -> Self {
        Self::reduce_small([
            _mm512_slli_epi64::<1>(self.0[0]),
            _mm512_slli_epi64::<1>(self.0[1]),
            _mm512_slli_epi64::<1>(self.0[2]),
            _mm512_slli_epi64::<1>(self.0[3]),
            _mm512_slli_epi64::<1>(self.0[4]),
        ])
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn shl<const S: u32>(self) -> Self {
        Self::reduce_small([
            _mm512_slli_epi64::<S>(self.0[0]),
            _mm512_slli_epi64::<S>(self.0[1]),
            _mm512_slli_epi64::<S>(self.0[2]),
            _mm512_slli_epi64::<S>(self.0[3]),
            _mm512_slli_epi64::<S>(self.0[4]),
        ])
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn mul3(self) -> Self {
        Self::reduce_small([
            _mm512_add_epi64(self.0[0], _mm512_slli_epi64::<1>(self.0[0])),
            _mm512_add_epi64(self.0[1], _mm512_slli_epi64::<1>(self.0[1])),
            _mm512_add_epi64(self.0[2], _mm512_slli_epi64::<1>(self.0[2])),
            _mm512_add_epi64(self.0[3], _mm512_slli_epi64::<1>(self.0[3])),
            _mm512_add_epi64(self.0[4], _mm512_slli_epi64::<1>(self.0[4])),
        ])
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sub(self, rhs: Self) -> Self {
        let p0 = _mm512_set1_epi64((4 * P0) as i64);
        let p1 = _mm512_set1_epi64((4 * P1) as i64);
        let p2 = _mm512_set1_epi64((4 * P2) as i64);
        let p3 = _mm512_set1_epi64((4 * P3) as i64);
        let p4 = _mm512_set1_epi64((4 * P4) as i64);
        Self::reduce_small([
            _mm512_sub_epi64(_mm512_add_epi64(self.0[0], p0), rhs.0[0]),
            _mm512_sub_epi64(_mm512_add_epi64(self.0[1], p1), rhs.0[1]),
            _mm512_sub_epi64(_mm512_add_epi64(self.0[2], p2), rhs.0[2]),
            _mm512_sub_epi64(_mm512_add_epi64(self.0[3], p3), rhs.0[3]),
            _mm512_sub_epi64(_mm512_add_epi64(self.0[4], p4), rhs.0[4]),
        ])
    }

    /// `self - (rhs << S) mod p` in ONE single `reduce_small` (valid for `S <= 3`: uses `+ 16*P`).
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sub_shl<const S: u32>(self, rhs: Self) -> Self {
        let p0 = _mm512_set1_epi64((16 * P0) as i64);
        let p1 = _mm512_set1_epi64((16 * P1) as i64);
        let p2 = _mm512_set1_epi64((16 * P2) as i64);
        let p3 = _mm512_set1_epi64((16 * P3) as i64);
        let p4 = _mm512_set1_epi64((16 * P4) as i64);
        Self::reduce_small([
            _mm512_sub_epi64(_mm512_add_epi64(self.0[0], p0), _mm512_slli_epi64::<S>(rhs.0[0])),
            _mm512_sub_epi64(_mm512_add_epi64(self.0[1], p1), _mm512_slli_epi64::<S>(rhs.0[1])),
            _mm512_sub_epi64(_mm512_add_epi64(self.0[2], p2), _mm512_slli_epi64::<S>(rhs.0[2])),
            _mm512_sub_epi64(_mm512_add_epi64(self.0[3], p3), _mm512_slli_epi64::<S>(rhs.0[3])),
            _mm512_sub_epi64(_mm512_add_epi64(self.0[4], p4), _mm512_slli_epi64::<S>(rhs.0[4])),
        ])
    }

    /// `self - a - (b << 1) mod p` in ONE single `reduce_small` (uses `+ 8*P`).
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sub_sub_dbl(self, a: Self, b: Self) -> Self {
        let p0 = _mm512_set1_epi64((8 * P0) as i64);
        let p1 = _mm512_set1_epi64((8 * P1) as i64);
        let p2 = _mm512_set1_epi64((8 * P2) as i64);
        let p3 = _mm512_set1_epi64((8 * P3) as i64);
        let p4 = _mm512_set1_epi64((8 * P4) as i64);
        Self::reduce_small([
            _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.0[0], p0), a.0[0]), _mm512_slli_epi64::<1>(b.0[0])),
            _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.0[1], p1), a.0[1]), _mm512_slli_epi64::<1>(b.0[1])),
            _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.0[2], p2), a.0[2]), _mm512_slli_epi64::<1>(b.0[2])),
            _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.0[3], p3), a.0[3]), _mm512_slli_epi64::<1>(b.0[3])),
            _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.0[4], p4), a.0[4]), _mm512_slli_epi64::<1>(b.0[4])),
        ])
    }

    /// `self - a - b mod p` in ONE single `reduce_small` (uses `+ 8*P`).
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sub_sub(self, a: Self, b: Self) -> Self {
        let p0 = _mm512_set1_epi64((8 * P0) as i64);
        let p1 = _mm512_set1_epi64((8 * P1) as i64);
        let p2 = _mm512_set1_epi64((8 * P2) as i64);
        let p3 = _mm512_set1_epi64((8 * P3) as i64);
        let p4 = _mm512_set1_epi64((8 * P4) as i64);
        Self::reduce_small([
            _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.0[0], p0), a.0[0]), b.0[0]),
            _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.0[1], p1), a.0[1]), b.0[1]),
            _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.0[2], p2), a.0[2]), b.0[2]),
            _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.0[3], p3), a.0[3]), b.0[3]),
            _mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(self.0[4], p4), a.0[4]), b.0[4]),
        ])
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn neg(self) -> Self {
        let p0 = _mm512_set1_epi64((4 * P0) as i64);
        let p1 = _mm512_set1_epi64((4 * P1) as i64);
        let p2 = _mm512_set1_epi64((4 * P2) as i64);
        let p3 = _mm512_set1_epi64((4 * P3) as i64);
        let p4 = _mm512_set1_epi64((4 * P4) as i64);
        Self::reduce_small([
            _mm512_sub_epi64(p0, self.0[0]),
            _mm512_sub_epi64(p1, self.0[1]),
            _mm512_sub_epi64(p2, self.0[2]),
            _mm512_sub_epi64(p3, self.0[3]),
            _mm512_sub_epi64(p4, self.0[4]),
        ])
    }

    /// Returns 8-bit mask of lanes that MIGHT be zero mod p (fast filter on limb 0; false positives rare).
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn maybe_zero_mask(self) -> u8 {
        let m0 = _mm512_cmpeq_epi64_mask(self.0[0], _mm512_setzero_si512());
        let mp = _mm512_cmpeq_epi64_mask(self.0[0], _mm512_set1_epi64(P0 as i64));
        m0 | mp
    }

    /// 8-way simultaneous secp256k1 field multiply via AVX-512 IFMA (`62 vpmadd52`).
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn mul_inline(self, rhs: Self) -> Self {
        let [a0, a1, a2, a3, a4] = self.0;
        let [b0, b1, b2, b3, b4] = rhs.0;
        let z = _mm512_setzero_si512();
        let m52 = _mm512_set1_epi64(M52 as i64);
        let m48 = _mm512_set1_epi64(M48 as i64);
        let r52 = _mm512_set1_epi64(R52 as i64);
        let kv = _mm512_set1_epi64(K as i64);

        // Upper columns t5..t9 (parallel 2-3 deep trees):
        let l5a = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a1, b4), a2, b3);
        let l5b = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a3, b2), a4, b1);
        let h4a = _mm512_madd52hi_epu64(
            _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a0, b4), a1, b3),
            a2,
            b2,
        );
        let h4b = _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a3, b1), a4, b0);
        let t5 = _mm512_add_epi64(_mm512_add_epi64(l5a, l5b), _mm512_add_epi64(h4a, h4b));

        let l6 = _mm512_madd52lo_epu64(
            _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a2, b4), a3, b3),
            a4,
            b2,
        );
        let h5a = _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a1, b4), a2, b3);
        let h5b = _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a3, b2), a4, b1);
        let t6 = _mm512_add_epi64(l6, _mm512_add_epi64(h5a, h5b));

        let l7 = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a3, b4), a4, b3);
        let h6 = _mm512_madd52hi_epu64(
            _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a2, b4), a3, b3),
            a4,
            b2,
        );
        let t7 = _mm512_add_epi64(l7, h6);

        let l8 = _mm512_madd52lo_epu64(z, a4, b4);
        let h7 = _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a3, b4), a4, b3);
        let t8 = _mm512_add_epi64(l8, h7);
        let t9 = _mm512_madd52hi_epu64(z, a4, b4);

        let u5 = _mm512_and_si512(t5, m52);
        let q5 = _mm512_srli_epi64::<52>(t5);
        let u6 = _mm512_and_si512(t6, m52);
        let q6 = _mm512_srli_epi64::<52>(t6);
        let u7 = _mm512_and_si512(t7, m52);
        let q7 = _mm512_srli_epi64::<52>(t7);
        let u8 = _mm512_and_si512(t8, m52);
        let u9 = _mm512_add_epi64(t9, _mm512_srli_epi64::<52>(t8));

        let t0 = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a0, b0), u5, r52);

        let t1a = _mm512_madd52lo_epu64(
            _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(z, a0, b0), a0, b1),
            a1,
            b0,
        );
        let t1b = _mm512_madd52lo_epu64(
            _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(z, u5, r52), u6, r52),
            q5,
            r52,
        );
        let t1 = _mm512_add_epi64(t1a, t1b);

        let t2a = _mm512_madd52lo_epu64(
            _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a0, b2), a1, b1),
            a2,
            b0,
        );
        let t2b = _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a0, b1), a1, b0);
        let t2c = _mm512_madd52lo_epu64(
            _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(z, u6, r52), u7, r52),
            q6,
            r52,
        );
        let t2 = _mm512_add_epi64(_mm512_add_epi64(t2a, t2b), t2c);

        let t3a = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a0, b3), a1, b2);
        let t3b = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a2, b1), a3, b0);
        let t3c = _mm512_madd52hi_epu64(
            _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a0, b2), a1, b1),
            a2,
            b0,
        );
        let t3d = _mm512_madd52lo_epu64(
            _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(z, u7, r52), u8, r52),
            q7,
            r52,
        );
        let t3 = _mm512_add_epi64(_mm512_add_epi64(t3a, t3b), _mm512_add_epi64(t3c, t3d));

        let t4a = _mm512_madd52lo_epu64(
            _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a0, b4), a1, b3),
            a2,
            b2,
        );
        let t4b = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a3, b1), a4, b0);
        let t4c = _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a0, b3), a1, b2);
        let t4d = _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a2, b1), a3, b0);
        let t4e = _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(z, u8, r52), u9, r52);
        let t4 = _mm512_add_epi64(
            _mm512_add_epi64(_mm512_add_epi64(t4a, t4b), _mm512_add_epi64(t4c, t4d)),
            t4e,
        );
        let hi_top = _mm512_madd52hi_epu64(z, u9, r52);

        let top = _mm512_add_epi64(
            _mm512_srli_epi64::<48>(t4),
            _mm512_slli_epi64::<4>(hi_top),
        );
        let t4 = _mm512_and_si512(t4, m48);
        let t0 = _mm512_madd52lo_epu64(t0, top, kv);
        let t1 = _mm512_madd52hi_epu64(t1, top, kv);

        let r0 = _mm512_and_si512(t0, m52);
        let t1 = _mm512_add_epi64(t1, _mm512_srli_epi64::<52>(t0));
        let r1 = _mm512_and_si512(t1, m52);
        let t2 = _mm512_add_epi64(t2, _mm512_srli_epi64::<52>(t1));
        let r2 = _mm512_and_si512(t2, m52);
        let t3 = _mm512_add_epi64(t3, _mm512_srli_epi64::<52>(t2));
        let r3 = _mm512_and_si512(t3, m52);
        let r4 = _mm512_add_epi64(t4, _mm512_srli_epi64::<52>(t3));

        Self([r0, r1, r2, r3, r4])
    }

    /// 8-way simultaneous secp256k1 field squaring (`42 vpmadd52` instead of 62: 32% fewer FMA ops!).
    /// Doubles off-diagonals on the accumulator (`add_epi64(x, x)`) before adding diagonals so
    /// every `vpmadd52` operand stays strictly `< 2^52`!
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sqr_inline(self) -> Self {
        let [a0, a1, a2, a3, a4] = self.0;
        let z = _mm512_setzero_si512();
        let m52 = _mm512_set1_epi64(M52 as i64);
        let m48 = _mm512_set1_epi64(M48 as i64);
        let r52 = _mm512_set1_epi64(R52 as i64);
        let kv = _mm512_set1_epi64(K as i64);

        // Compute off-diagonal lo & hi (10 pairs: 01, 02, 03, 04, 12, 13, 14, 23, 24, 34), double, add diagonals!
        let o1_lo = _mm512_madd52lo_epu64(z, a0, a1);
        let o1_hi = _mm512_madd52hi_epu64(z, a0, a1);

        let o2_lo = _mm512_madd52lo_epu64(z, a0, a2);
        let o2_hi = _mm512_madd52hi_epu64(z, a0, a2);

        let o3_lo = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a0, a3), a1, a2);
        let o3_hi = _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a0, a3), a1, a2);

        let o4_lo = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a0, a4), a1, a3);
        let o4_hi = _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a0, a4), a1, a3);

        let o5_lo = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a1, a4), a2, a3);
        let o5_hi = _mm512_madd52hi_epu64(_mm512_madd52hi_epu64(z, a1, a4), a2, a3);

        let o6_lo = _mm512_madd52lo_epu64(z, a2, a4);
        let o6_hi = _mm512_madd52hi_epu64(z, a2, a4);

        let o7_lo = _mm512_madd52lo_epu64(z, a3, a4);
        let o7_hi = _mm512_madd52hi_epu64(z, a3, a4);

        // Combine columns t5..t9:
        let t5 = _mm512_madd52hi_epu64(
            _mm512_slli_epi64::<1>(_mm512_add_epi64(o5_lo, o4_hi)),
            a2,
            a2,
        );
        let t6 = _mm512_madd52lo_epu64(
            _mm512_slli_epi64::<1>(_mm512_add_epi64(o6_lo, o5_hi)),
            a3,
            a3,
        );
        let t7 = _mm512_madd52hi_epu64(
            _mm512_slli_epi64::<1>(_mm512_add_epi64(o7_lo, o6_hi)),
            a3,
            a3,
        );
        let t8 = _mm512_madd52lo_epu64(_mm512_slli_epi64::<1>(o7_hi), a4, a4);
        let t9 = _mm512_madd52hi_epu64(z, a4, a4);

        let u5 = _mm512_and_si512(t5, m52);
        let q5 = _mm512_srli_epi64::<52>(t5);
        let u6 = _mm512_and_si512(t6, m52);
        let q6 = _mm512_srli_epi64::<52>(t6);
        let u7 = _mm512_and_si512(t7, m52);
        let q7 = _mm512_srli_epi64::<52>(t7);
        let u8 = _mm512_and_si512(t8, m52);
        let u9 = _mm512_add_epi64(t9, _mm512_srli_epi64::<52>(t8));

        // Combine columns t0..t4 + R52 fold:
        let t0 = _mm512_madd52lo_epu64(_mm512_madd52lo_epu64(z, a0, a0), u5, r52);

        let t1a = _mm512_madd52hi_epu64(_mm512_slli_epi64::<1>(o1_lo), a0, a0);
        let t1b = _mm512_madd52lo_epu64(
            _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(z, u5, r52), u6, r52),
            q5,
            r52,
        );
        let t1 = _mm512_add_epi64(t1a, t1b);

        let t2a = _mm512_madd52lo_epu64(
            _mm512_slli_epi64::<1>(_mm512_add_epi64(o2_lo, o1_hi)),
            a1,
            a1,
        );
        let t2b = _mm512_madd52lo_epu64(
            _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(z, u6, r52), u7, r52),
            q6,
            r52,
        );
        let t2 = _mm512_add_epi64(t2a, t2b);

        let t3a = _mm512_madd52hi_epu64(
            _mm512_slli_epi64::<1>(_mm512_add_epi64(o3_lo, o2_hi)),
            a1,
            a1,
        );
        let t3b = _mm512_madd52lo_epu64(
            _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(z, u7, r52), u8, r52),
            q7,
            r52,
        );
        let t3 = _mm512_add_epi64(t3a, t3b);

        let t4a = _mm512_madd52lo_epu64(
            _mm512_slli_epi64::<1>(_mm512_add_epi64(o4_lo, o3_hi)),
            a2,
            a2,
        );
        let t4b = _mm512_madd52lo_epu64(_mm512_madd52hi_epu64(z, u8, r52), u9, r52);
        let t4 = _mm512_add_epi64(t4a, t4b);
        let hi_top = _mm512_madd52hi_epu64(z, u9, r52);

        let top = _mm512_add_epi64(
            _mm512_srli_epi64::<48>(t4),
            _mm512_slli_epi64::<4>(hi_top),
        );
        let t4 = _mm512_and_si512(t4, m48);
        let t0 = _mm512_madd52lo_epu64(t0, top, kv);
        let t1 = _mm512_madd52hi_epu64(t1, top, kv);

        let r0 = _mm512_and_si512(t0, m52);
        let t1 = _mm512_add_epi64(t1, _mm512_srli_epi64::<52>(t0));
        let r1 = _mm512_and_si512(t1, m52);
        let t2 = _mm512_add_epi64(t2, _mm512_srli_epi64::<52>(t1));
        let r2 = _mm512_and_si512(t2, m52);
        let t3 = _mm512_add_epi64(t3, _mm512_srli_epi64::<52>(t2));
        let r3 = _mm512_and_si512(t3, m52);
        let r4 = _mm512_add_epi64(t4, _mm512_srli_epi64::<52>(t3));

        Self([r0, r1, r2, r3, r4])
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sqr_n(mut self, n: u32) -> Self {
        for _ in 0..n {
            self = self.sqr();
        }
        self
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn mul(self, rhs: Self) -> Self {
        self.mul_inline(rhs)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sqr(self) -> Self {
        self.sqr_inline()
    }

    /// 8-way square root `self^((p+1)/4) mod p` (255 `Fe8::sqr` + 13 `Fe8::mul`).
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sqrt_x8(self) -> Self {
        let x2 = self.sqr().mul(self);
        let x3 = x2.sqr().mul(self);
        let x6 = x3.sqr_n(3).mul(x3);
        let x9 = x6.sqr_n(3).mul(x3);
        let x11 = x9.sqr_n(2).mul(x2);
        let x22 = x11.sqr_n(11).mul(x11);
        let x44 = x22.sqr_n(22).mul(x22);
        let x88 = x44.sqr_n(44).mul(x44);
        let x176 = x88.sqr_n(88).mul(x88);
        let x220 = x176.sqr_n(44).mul(x44);
        let x223 = x220.sqr_n(3).mul(x3);
        x223.sqr_n(23).mul(x22).sqr_n(6).mul(x2).sqr_n(2)
    }
}

/// Signed Booth fixed-window recoding for a 129-bit GLV `SignedHalf`.
/// Returns digits in `[-(2^(W-1)), +(2^(W-1))]` such that `sum d[j] * 2^(j*W) == signed(half)`.
#[inline(always)]
fn booth_recode<const W: usize, const NW: usize>(half: SignedHalf) -> [i16; NW] {
    let half_w = 1u64 << (W - 1);
    let full_w = 1i32 << W;
    let mask = (1u64 << W) - 1;
    let m = half.mag;
    let mut out = [0i16; NW];
    let mut carry = 0u64;
    for j in 0..NW {
        let bit = j * W;
        let word = bit >> 6;
        let sh = bit & 63;
        let lo = if word < 3 { m[word] >> sh } else { 0 };
        let hi = if sh > 0 && word + 1 < 3 {
            m[word + 1] << (64 - sh)
        } else {
            0
        };
        let raw = ((lo | hi) & mask) + carry;
        let (d, nc) = if raw > half_w {
            ((raw as i32) - full_w, 1u64)
        } else {
            (raw as i32, 0u64)
        };
        carry = nc;
        out[j] = if half.neg { -d as i16 } else { d as i16 };
    }
    debug_assert_eq!(carry, 0);
    out
}

/// 8-way Jacobian point (each lane has its own `infinity` bit in `inf_mask`).
#[derive(Clone, Copy)]
struct Jac8 {
    x: Fe8,
    y: Fe8,
    z: Fe8,
    inf_mask: u8,
}

impl Jac8 {
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    unsafe fn identity() -> Self {
        Self {
            x: Fe8::zero(),
            y: Fe8::one(),
            z: Fe8::zero(),
            inf_mask: 0xFF,
        }
    }

    /// 8-way `count` consecutive point doublings (`3M + 4S` per doubling, zero divergence!).
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    unsafe fn dbl_n(&mut self, count: u32) {
        if self.inf_mask == 0xFF {
            return;
        }
        let mut x = self.x;
        let mut y = self.y;
        let mut z = self.z;
        for _ in 0..count {
            let yz = y.mul(z);
            let s = y.sqr();
            let xx = x.sqr();
            let m = xx.mul3();
            let xs = x.mul(s);
            let t = xs.shl::<2>();
            let m2 = m.sqr();
            let s2_8 = s.sqr().shl::<3>();
            let x3 = m2.sub(t.dbl());
            let y3 = m.mul(t.sub(x3)).sub(s2_8);
            let z3 = yz.dbl();
            x = x3;
            y = y3;
            z = z3;
        }
        self.x = x;
        self.y = y;
        self.z = z;
    }

    /// Masked 8-way mixed addition of affine point `(bx, by)` in the `global_z` frame.
    /// Returns a bitmask of any lanes that hit `h == 0` (astronomically rare; caller falls back).
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    unsafe fn add_affine_masked(&mut self, bx: Fe8, by: Fe8, active_mask: u8) -> u8 {
        if active_mask == 0 {
            return 0;
        }
        // Lanes currently at infinity that become active: initialize directly!
        let init_mask = active_mask & self.inf_mask;
        let add_mask = active_mask & !self.inf_mask;

        let mut collision_mask = 0u8;
        if add_mask != 0 {
            let z1z1 = self.z.sqr();
            let u2 = bx.mul(z1z1);
            let s2 = by.mul(self.z).mul(z1z1);
            let h = u2.sub(self.x);
            let r = s2.sub(self.y);

            let maybe_zero = h.maybe_zero_mask() & add_mask;
            if maybe_zero != 0 {
                let h_fes = h.to_fes();
                for lane in 0..8 {
                    if ((maybe_zero >> lane) & 1) != 0 && h_fes[lane].is_zero_weak() {
                        collision_mask |= 1u8 << lane;
                    }
                }
            }

            // madd-2007-bl (7M + 4S): trades 1 Fe8::mul (62 vpmadd52) for 1 Fe8::sqr (42 vpmadd52)!
            let hh = h.sqr();
            let i = hh.shl::<2>();
            let j = h.mul(i);
            let r2 = r.dbl();
            let v = self.x.mul(i);
            let x3 = r2.sqr().sub(j).sub(v.dbl());
            let y3 = r2.mul(v.sub(x3)).sub(self.y.mul(j).dbl());
            let z3 = self.z.add(h).sqr().sub(z1z1).sub(hh);

            let write_mask = add_mask & !collision_mask;
            self.x = self.x.select(write_mask, x3);
            self.y = self.y.select(write_mask, y3);
            self.z = self.z.select(write_mask, z3);
        }

        if init_mask != 0 {
            self.x = self.x.select(init_mask, bx);
            self.y = self.y.select(init_mask, by);
            self.z = self.z.select(init_mask, Fe8::one());
            self.inf_mask &= !init_mask;
        }
        collision_mask
    }

    /// Masked 8-way mixed addition of real affine `G` multiples into the `global_z` accumulator.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    unsafe fn add_affine_global_z_masked(
        &mut self,
        bx: Fe8,
        by: Fe8,
        gz: Fe8,
        gz2: Fe8,
        gz3: Fe8,
        active_mask: u8,
    ) -> u8 {
        if active_mask == 0 {
            return 0;
        }
        let init_mask = active_mask & self.inf_mask;
        let add_mask = active_mask & !self.inf_mask;

        let mut collision_mask = 0u8;
        if add_mask != 0 {
            let az = self.z.mul(gz);
            let z1z1 = az.sqr();
            let u2 = bx.mul(z1z1);
            let s2 = by.mul(az).mul(z1z1);
            let h = u2.sub(self.x);
            let r = s2.sub(self.y);

            let maybe_zero = h.maybe_zero_mask() & add_mask;
            if maybe_zero != 0 {
                let h_fes = h.to_fes();
                for lane in 0..8 {
                    if ((maybe_zero >> lane) & 1) != 0 && h_fes[lane].is_zero_weak() {
                        collision_mask |= 1u8 << lane;
                    }
                }
            }

            let hh = h.sqr();
            let hhh = h.mul(hh);
            let v = self.x.mul(hh);
            let x3 = r.sqr().sub(hhh).sub(v.dbl());
            let y3 = r.mul(v.sub(x3)).sub(self.y.mul(hhh));
            let z3 = self.z.mul(h);

            let write_mask = add_mask & !collision_mask;
            self.x = self.x.select(write_mask, x3);
            self.y = self.y.select(write_mask, y3);
            self.z = self.z.select(write_mask, z3);
        }

        if init_mask != 0 {
            let ix = bx.mul(gz2);
            let iy = by.mul(gz3);
            self.x = self.x.select(init_mask, ix);
            self.y = self.y.select(init_mask, iy);
            self.z = self.z.select(init_mask, Fe8::one());
            self.inf_mask &= !init_mask;
        }
        collision_mask
    }
}

/// Build 8-way co-Z table `[1R, 2R, 3R, ..., 8R]` (plus `lambda` images) in one shared `global_z` frame!
/// Uses `1R` as the step (7 co-Z additions + 7 rescales, ZERO modular inversions!).
#[inline(never)]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
unsafe fn build_r_table_x8(rx: Fe8, ry: Fe8) -> ([Fe8; 8], [Fe8; 8], [Fe8; 8], Fe8) {
    let mut tx = [Fe8::zero(); 8];
    let mut ty = [Fe8::zero(); 8];
    let mut ratios = [Fe8::one(); 8];

    // Entry 0 (1R) and Entry 1 (2R) share Z_0 = 2 * ry:
    let xx = rx.sqr();
    let yy = ry.sqr();
    let m = xx.mul3();
    let t = rx.mul(yy).shl::<2>(); // 4 * rx * ry^2
    let yyyy8 = yy.sqr().shl::<3>(); // 8 * ry^4
    let x2 = m.sqr().sub(t.dbl());
    let y2 = m.mul(t.sub(x2)).sub(yyyy8);

    tx[0] = t;
    ty[0] = yyyy8;
    tx[1] = x2;
    ty[1] = y2;

    let mut step_x = t;
    let mut step_y = yyyy8;
    let mut cur_x = x2;
    let mut cur_y = y2;

    // Entries 2..8: 3R, 4R, 5R, 6R, 7R, 8R = cur + 1R in co-Z!
    for idx in 2..8 {
        let h = step_x.sub(cur_x);
        let rv = step_y.sub(cur_y);
        let hh = h.sqr();
        let hhh = h.mul(hh);
        let v = cur_x.mul(hh);
        let nx = rv.sqr().sub(hhh).sub(v.dbl());
        let ny = rv.mul(v.sub(nx)).sub(cur_y.mul(hhh));
        if idx + 1 < 8 {
            step_x = v.add(hhh);
            step_y = step_y.mul(hhh);
        }
        cur_x = nx;
        cur_y = ny;
        tx[idx] = nx;
        ty[idx] = ny;
        ratios[idx] = h;
    }

    // Rescale entries 6 down to 0 so all 8 entries share final Z = 2 * ry * prod(ratios[2..8]):
    // Note: entry 0 and entry 1 BOTH had Z = 2*ry before ratios[2], so ratios[1] == 1!
    let mut scale = Fe8::one();
    for idx in (0..7).rev() {
        if idx >= 1 {
            scale = scale.mul(ratios[idx + 1]);
        }
        let s2 = scale.sqr();
        let s3 = s2.mul(scale);
        tx[idx] = tx[idx].mul(s2);
        ty[idx] = ty[idx].mul(s3);
    }

    let beta = Fe8::splat(BETA_52);
    let mut tx_lam = [Fe8::zero(); 8];
    for idx in 0..8 {
        tx_lam[idx] = tx[idx].mul(beta);
    }

    let global_z = ry.dbl().mul(scale);
    (tx, tx_lam, ty, global_z)
}

/// Select per-lane affine `(x, y)` from an 8-entry `Fe8` table using signed digits in `[-8, +8]`.
/// Returns `(bx, by, active_mask)`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
unsafe fn select_r_x8(
    tx: &[Fe8; 8],
    ty: &[Fe8; 8],
    digits: &[i16; 8],
) -> (Fe8, Fe8, u8) {
    let mut active = 0u8;
    let mut neg_mask = 0u8;
    let mut abs_d = [0u8; 8];
    for lane in 0..8 {
        let d = digits[lane];
        if d != 0 {
            active |= 1u8 << lane;
            if d < 0 {
                neg_mask |= 1u8 << lane;
                abs_d[lane] = (-d) as u8;
            } else {
                abs_d[lane] = d as u8;
            }
        }
    }
    if active == 0 {
        return (Fe8::zero(), Fe8::zero(), 0);
    }
    let abs_vec = _mm512_set_epi64(
        abs_d[7] as i64,
        abs_d[6] as i64,
        abs_d[5] as i64,
        abs_d[4] as i64,
        abs_d[3] as i64,
        abs_d[2] as i64,
        abs_d[1] as i64,
        abs_d[0] as i64,
    );
    let mut bx = tx[0];
    let mut by = ty[0];
    for idx in 1..8usize {
        let m = _mm512_cmpeq_epi64_mask(abs_vec, _mm512_set1_epi64((idx + 1) as i64));
        if m != 0 {
            bx = bx.select(m, tx[idx]);
            by = by.select(m, ty[idx]);
        }
    }
    if neg_mask != 0 {
        by = by.select(neg_mask, by.neg());
    }
    (bx, by, active)
}

/// Gather per-lane affine `(x, y)` from `G_12BIT_52` using AVX-512 `vpgatherqq` (zero store-forwarding stalls!).
#[inline]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
unsafe fn gather_g12_x8(digits: &[i16; 8], apply_beta: bool) -> (Fe8, Fe8, u8) {
    let mut active = 0u8;
    let mut neg_mask = 0u8;
    let mut offsets = [0i64; 8];
    for lane in 0..8 {
        let d = digits[lane];
        if d != 0 {
            active |= 1u8 << lane;
            let mag = if d < 0 {
                neg_mask |= 1u8 << lane;
                (-d) as i64
            } else {
                d as i64
            };
            offsets[lane] = (mag - 1) * 10;
        }
    }
    if active == 0 {
        return (Fe8::zero(), Fe8::zero(), 0);
    }
    let idx = _mm512_loadu_si512(offsets.as_ptr() as *const __m512i);
    let base = G_12BIT_52.0.as_ptr() as *const i64;
    let z = _mm512_setzero_si512();
    let bx = if apply_beta {
        let mut b_offsets = [0i64; 8];
        for lane in 0..8 {
            b_offsets[lane] = offsets[lane] >> 1;
        }
        let b_idx = _mm512_loadu_si512(b_offsets.as_ptr() as *const __m512i);
        let b_base = G_12BIT_BETA_X52.0.as_ptr() as *const i64;
        Fe8([
            _mm512_mask_i64gather_epi64::<8>(z, active, b_idx, b_base.add(0)),
            _mm512_mask_i64gather_epi64::<8>(z, active, b_idx, b_base.add(1)),
            _mm512_mask_i64gather_epi64::<8>(z, active, b_idx, b_base.add(2)),
            _mm512_mask_i64gather_epi64::<8>(z, active, b_idx, b_base.add(3)),
            _mm512_mask_i64gather_epi64::<8>(z, active, b_idx, b_base.add(4)),
        ])
    } else {
        Fe8([
            _mm512_mask_i64gather_epi64::<8>(z, active, idx, base.add(0)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx, base.add(1)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx, base.add(2)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx, base.add(3)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx, base.add(4)),
        ])
    };
    let mut by = Fe8([
        _mm512_mask_i64gather_epi64::<8>(z, active, idx, base.add(5)),
        _mm512_mask_i64gather_epi64::<8>(z, active, idx, base.add(6)),
        _mm512_mask_i64gather_epi64::<8>(z, active, idx, base.add(7)),
        _mm512_mask_i64gather_epi64::<8>(z, active, idx, base.add(8)),
        _mm512_mask_i64gather_epi64::<8>(z, active, idx, base.add(9)),
    ]);
    if neg_mask != 0 {
        by = by.select(neg_mask, by.neg());
    }
    (bx, by, active)
}

#[inline(always)]
fn lt_u256(a: [u64; 4], b: [u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

/// 8-way AVX-512 IFMA batched Ethereum `ecrecover` -> 8 Ethereum addresses.
/// Handles invalid signatures, non-residue x, `recid >= 2`, and rare point collisions exactly.
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
pub unsafe fn ecrecover_address_batch8(
    msgs: &[[u8; 32]; 8],
    sigs: &[[u8; 64]; 8],
    recids: &[u8; 8],
) -> [Option<[u8; 20]>; 8] {
    let mut valid_mask = 0xFFu8;
    let mut r_arr = [Scalar::ONE; 8];
    let mut s_arr = [Scalar::ONE; 8];
    let mut z_arr = [Scalar::ZERO; 8];
    let mut x_arr = [Fe::ONE; 8];
    let mut y_odd_mask = 0u8;

    for i in 0..8 {
        if recids[i] > 3 {
            valid_mask &= !(1u8 << i);
            continue;
        }
        let Some(r) = Scalar::from_be_bytes_canonical(sigs[i][0..32].try_into().unwrap()) else {
            valid_mask &= !(1u8 << i);
            continue;
        };
        let Some(s) = Scalar::from_be_bytes_canonical(sigs[i][32..64].try_into().unwrap()) else {
            valid_mask &= !(1u8 << i);
            continue;
        };
        if r.is_zero() || s.is_zero() {
            valid_mask &= !(1u8 << i);
            continue;
        }
        let x_fe = if (recids[i] & 2) == 0 {
            Fe(r.0)
        } else {
            if !lt_u256(r.0, P_MINUS_N) {
                valid_mask &= !(1u8 << i);
                continue;
            }
            let mut xw = [0u64; 4];
            let mut c = 0u128;
            for k in 0..4 {
                let sum = r.0[k] as u128 + N[k] as u128 + c;
                xw[k] = sum as u64;
                c = sum >> 64;
            }
            debug_assert!(lt_u256(xw, P));
            Fe(xw)
        };
        r_arr[i] = r;
        s_arr[i] = s;
        z_arr[i] = Scalar::from_be_bytes_reduce(&msgs[i]);
        x_arr[i] = x_fe;
        if (recids[i] & 1) != 0 {
            y_odd_mask |= 1u8 << i;
        }
    }

    // 1. 8-way AVX-512 IFMA decompress: y = sqrt(x^3 + 7)
    let rx = Fe8::from_fes(&x_arr);
    let seven = Fe8::splat([7, 0, 0, 0, 0]);
    let rhs = rx.sqr().mul(rx).add(seven);
    let y_cand = rhs.sqrt_x8();
    let diff = y_cand.sqr().sub(rhs);
    let y_fes = y_cand.to_fes();
    let diff_fes = diff.to_fes();
    let mut y_canon = [Fe::ONE; 8];
    for i in 0..8 {
        if ((valid_mask >> i) & 1) == 0 {
            continue;
        }
        if !diff_fes[i].is_zero_weak() {
            valid_mask &= !(1u8 << i);
            continue;
        }
        let mut yn = y_fes[i].normalize();
        if ((yn.0[0] & 1) != 0) != (((y_odd_mask >> i) & 1) != 0) {
            yn = yn.neg();
        }
        y_canon[i] = yn;
    }
    let ry = Fe8::from_fes(&y_canon);

    // 2. Montgomery batch inversion of r_arr[0..8] mod n (1 SafeGCD for all 8 sigs!)
    let mut pref_n = [Scalar::ONE; 8];
    pref_n[0] = r_arr[0];
    for i in 1..8 {
        pref_n[i] = pref_n[i - 1].mul(r_arr[i]);
    }
    let mut inv_all_n = Scalar(invert_mod_n(pref_n[7].0));
    let mut r_inv = [Scalar::ONE; 8];
    for i in (0..8).rev() {
        r_inv[i] = if i == 0 {
            inv_all_n
        } else {
            inv_all_n.mul(pref_n[i - 1])
        };
        inv_all_n = inv_all_n.mul(r_arr[i]);
    }

    // 3. GLV split + Booth recoding: w=4 (33 windows) for R, w=12 (11 windows) for G!
    let mut r1_w = [[0i16; 33]; 8];
    let mut r2_w = [[0i16; 33]; 8];
    let mut g1_w = [[0i16; 11]; 8];
    let mut g2_w = [[0i16; 11]; 8];
    for i in 0..8 {
        let u1 = z_arr[i].mul(r_inv[i]).neg();
        let u2 = s_arr[i].mul(r_inv[i]);
        let (g1_h, g2_h) = u1.split_lambda();
        let (r1_h, r2_h) = u2.split_lambda();
        r1_w[i] = booth_recode::<4, 33>(r1_h);
        r2_w[i] = booth_recode::<4, 33>(r2_h);
        g1_w[i] = booth_recode::<12, 11>(g1_h);
        g2_w[i] = booth_recode::<12, 11>(g2_h);
    }

    // 4. 8-way co-Z R table + fixed-window Strauss-Shamir loop (bits 128 down to 0, step 4)
    let (r_tx, r_tx_lam, r_ty, global_z) = build_r_table_x8(rx, ry);
    let gz2 = global_z.sqr();
    let gz3 = gz2.mul(global_z);

    let mut acc = Jac8::identity();
    let mut fallback_mask = 0u8;

    for win in (0..33usize).rev() {
        if win < 32 {
            acc.dbl_n(4);
        }
        // R1 stream (every 4-bit window)
        let d_r1 = [
            r1_w[0][win], r1_w[1][win], r1_w[2][win], r1_w[3][win],
            r1_w[4][win], r1_w[5][win], r1_w[6][win], r1_w[7][win],
        ];
        let (bx, by, m) = select_r_x8(&r_tx, &r_ty, &d_r1);
        fallback_mask |= acc.add_affine_masked(bx, by, m);

        // R2 stream (every 4-bit window)
        let d_r2 = [
            r2_w[0][win], r2_w[1][win], r2_w[2][win], r2_w[3][win],
            r2_w[4][win], r2_w[5][win], r2_w[6][win], r2_w[7][win],
        ];
        let (bx, by, m) = select_r_x8(&r_tx_lam, &r_ty, &d_r2);
        fallback_mask |= acc.add_affine_masked(bx, by, m);

        // G1 & G2 streams aligned at every 12-bit boundary: win = 30, 27, 24, ..., 3, 0!
        if win <= 30 && (win % 3) == 0 {
            let gwin = win / 3;
            let d_g1 = [
                g1_w[0][gwin], g1_w[1][gwin], g1_w[2][gwin], g1_w[3][gwin],
                g1_w[4][gwin], g1_w[5][gwin], g1_w[6][gwin], g1_w[7][gwin],
            ];
            let (bx, by, m) = gather_g12_x8(&d_g1, false);
            fallback_mask |= acc.add_affine_global_z_masked(bx, by, global_z, gz2, gz3, m);

            let d_g2 = [
                g2_w[0][gwin], g2_w[1][gwin], g2_w[2][gwin], g2_w[3][gwin],
                g2_w[4][gwin], g2_w[5][gwin], g2_w[6][gwin], g2_w[7][gwin],
            ];
            let (bx, by, m) = gather_g12_x8(&d_g2, true);
            fallback_mask |= acc.add_affine_global_z_masked(bx, by, global_z, gz2, gz3, m);
        }
    }

    // 5. Montgomery batch inversion of Z_final = acc.z * global_z mod p (1 SafeGCD for all 8 sigs!)
    let z_final = acc.z.mul(global_z);
    let z_fes = z_final.to_fes();
    let mut z_safe = [Fe::ONE; 8];
    for i in 0..8 {
        let zn = z_fes[i].normalize();
        if ((acc.inf_mask >> i) & 1) != 0 || zn == Fe::ZERO {
            valid_mask &= !(1u8 << i);
        } else {
            z_safe[i] = zn;
        }
    }

    let mut pref_p = [Fe::ONE; 8];
    pref_p[0] = z_safe[0];
    for i in 1..8 {
        pref_p[i] = pref_p[i - 1].mul(z_safe[i]);
    }
    let mut inv_all_p = Fe(invert_mod_p(pref_p[7].normalize().0));
    let mut z_inv = [Fe::ONE; 8];
    for i in (0..8).rev() {
        z_inv[i] = if i == 0 {
            inv_all_p
        } else {
            inv_all_p.mul(pref_p[i - 1])
        };
        inv_all_p = inv_all_p.mul(z_safe[i]);
    }

    let z_inv8 = Fe8::from_fes(&z_inv);
    let z_inv2 = z_inv8.sqr();
    let z_inv3 = z_inv2.mul(z_inv8);
    let qx = acc.x.mul(z_inv2).to_fes();
    let qy = acc.y.mul(z_inv3).to_fes();

    // 6. Serialize 8 uncompressed pubkeys + 8-way AVX-512 Keccak-256!
    let mut pubkeys = [[0u8; 64]; 8];
    for i in 0..8 {
        qx[i].write_be_bytes((&mut pubkeys[i][0..32]).try_into().unwrap());
        qy[i].write_be_bytes((&mut pubkeys[i][32..64]).try_into().unwrap());
    }
        let addrs = keccak256_64_x8_addresses(&pubkeys);

    let mut out = [None; 8];
    for i in 0..8 {
        if ((fallback_mask >> i) & 1) != 0 {
            out[i] = ecrecover_address(&msgs[i], &sigs[i], recids[i]);
        } else if ((valid_mask >> i) & 1) != 0 {
            out[i] = Some(addrs[i]);
        }
    }
    out
}
