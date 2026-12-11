//! 16-way (`2x8` interleaved) AVX-512 IFMA independent per-signature Ed25519 verification.
//!
//! Computes exact independent `[bool; 16]` results (immune to invalid-signature batch poisoning)
//! using:
//! - 5x51-bit `F_{2^255 - 19}` arithmetic with **50 `vpmadd52` mul / 30 `vpmadd52` sqr** and
//!   zero-`vpmadd52` shift-add `19 * hi` reduction.
//! - 2x 8-way AVX-512 ZMM SHA-512 for `k = SHA-512(R || A || M) mod L`.
//! - 16-way IFMA decompression of both `A` and `R` via `(p-5)/8` addition chain (zero inversions).
//! - Complete twisted Edwards extended coordinates (`4M + 4S` dbl, `7M` affine Niels `B` add,
//!   `8M` projective Niels `A` add) with zero collision branches and zero final inversion.

#![cfg(target_arch = "x86_64")]
#![allow(clippy::too_many_arguments, dead_code)]

use core::arch::x86_64::*;
use core::mem::MaybeUninit;

use super::{
    field::M51,
    scalar::{parse_canonical_le, reduce_512_mod_l},
    sha512::sha512_ram_x8_avx512,
    table::ED25519_B_11BIT_51,
};

const D51: [u64; 5] = [
    0x34dca135978a3,
    0x1a8283b156ebd,
    0x5e7a26001c029,
    0x739c663a03cbb,
    0x52036cee2b6ff,
];
const D2_51: [u64; 5] = [
    0x69b9426b2f159,
    0x35050762add7a,
    0x3cf44c0038052,
    0x6738cc7407977,
    0x2406d9dc56dff,
];
const SQRT_M1_51: [u64; 5] = [
    0x61b274a0ea0b0,
    0xd5a5fc8f189d,
    0x7ef5e9cbd0c60,
    0x78595a6804c9e,
    0x2b8324804fc1d,
];

/// 8-way `F_{2^255-19}` element in 5x51-bit limbs (each limb <= 52 bits before mul/sqr -> <= 51 bits after reduce).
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
    unsafe fn one() -> Self {
        let z = _mm512_setzero_si512();
        Self {
            l: [_mm512_set1_epi64(1), z, z, z, z],
        }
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
    unsafe fn from_8x5u64(vals: &[[u64; 5]; 8]) -> Self {
        let mut l0 = [0u64; 8];
        let mut l1 = [0u64; 8];
        let mut l2 = [0u64; 8];
        let mut l3 = [0u64; 8];
        let mut l4 = [0u64; 8];
        for i in 0..8 {
            l0[i] = vals[i][0];
            l1[i] = vals[i][1];
            l2[i] = vals[i][2];
            l3[i] = vals[i][3];
            l4[i] = vals[i][4];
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

    /// `19 * x` using 3 shifts+adds (`(x << 4) + (x << 1) + x`), zero IFMA ops!
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn mul19(x: __m512i) -> __m512i {
        let x16 = _mm512_slli_epi64::<4>(x);
        let x2 = _mm512_slli_epi64::<1>(x);
        _mm512_add_epi64(_mm512_add_epi64(x16, x2), x)
    }

    /// Carry-propagate 5 limbs strictly into `[0, 2^51)`.
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn reduce(mut self) -> Self {
        let m51 = _mm512_set1_epi64(M51 as i64);
        let c0 = _mm512_srli_epi64::<51>(self.l[0]);
        self.l[0] = _mm512_and_si512(self.l[0], m51);
        self.l[1] = _mm512_add_epi64(self.l[1], c0);
        let c1 = _mm512_srli_epi64::<51>(self.l[1]);
        self.l[1] = _mm512_and_si512(self.l[1], m51);
        self.l[2] = _mm512_add_epi64(self.l[2], c1);
        let c2 = _mm512_srli_epi64::<51>(self.l[2]);
        self.l[2] = _mm512_and_si512(self.l[2], m51);
        self.l[3] = _mm512_add_epi64(self.l[3], c2);
        let c3 = _mm512_srli_epi64::<51>(self.l[3]);
        self.l[3] = _mm512_and_si512(self.l[3], m51);
        self.l[4] = _mm512_add_epi64(self.l[4], c3);
        let c4 = _mm512_srli_epi64::<51>(self.l[4]);
        self.l[4] = _mm512_and_si512(self.l[4], m51);
        self.l[0] = _mm512_add_epi64(self.l[0], Self::mul19(c4));
        let c0b = _mm512_srli_epi64::<51>(self.l[0]);
        self.l[0] = _mm512_and_si512(self.l[0], m51);
        self.l[1] = _mm512_add_epi64(self.l[1], c0b);
        self
    }

    /// Strict canonical reduction into `[0, 2^255 - 19)`.
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn canonical(self) -> Self {
        let mut s = self.reduce();
        let m51 = _mm512_set1_epi64(M51 as i64);
        let c19 = _mm512_set1_epi64(19);
        // Check if s + 19 >= 2^255
        let q = _mm512_srli_epi64::<51>(_mm512_add_epi64(s.l[0], c19));
        let q = _mm512_srli_epi64::<51>(_mm512_add_epi64(s.l[1], q));
        let q = _mm512_srli_epi64::<51>(_mm512_add_epi64(s.l[2], q));
        let q = _mm512_srli_epi64::<51>(_mm512_add_epi64(s.l[3], q));
        let q = _mm512_srli_epi64::<51>(_mm512_add_epi64(s.l[4], q));
        // If q == 1, add 19 and wrap mod 2^255
        let add19 = Self::mul19(q);
        s.l[0] = _mm512_add_epi64(s.l[0], add19);
        let c0 = _mm512_srli_epi64::<51>(s.l[0]);
        s.l[0] = _mm512_and_si512(s.l[0], m51);
        s.l[1] = _mm512_add_epi64(s.l[1], c0);
        let c1 = _mm512_srli_epi64::<51>(s.l[1]);
        s.l[1] = _mm512_and_si512(s.l[1], m51);
        s.l[2] = _mm512_add_epi64(s.l[2], c1);
        let c2 = _mm512_srli_epi64::<51>(s.l[2]);
        s.l[2] = _mm512_and_si512(s.l[2], m51);
        s.l[3] = _mm512_add_epi64(s.l[3], c2);
        let c3 = _mm512_srli_epi64::<51>(s.l[3]);
        s.l[3] = _mm512_and_si512(s.l[3], m51);
        s.l[4] = _mm512_and_si512(_mm512_add_epi64(s.l[4], c3), m51);
        s
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn is_zero_mask(self) -> __mmask8 {
        let c = self.canonical();
        let any = _mm512_or_si512(
            _mm512_or_si512(c.l[0], c.l[1]),
            _mm512_or_si512(_mm512_or_si512(c.l[2], c.l[3]), c.l[4]),
        );
        _mm512_cmpeq_epu64_mask(any, _mm512_setzero_si512())
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn is_odd_mask(self) -> __mmask8 {
        let c = self.canonical();
        _mm512_test_epi64_mask(c.l[0], _mm512_set1_epi64(1))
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
        .reduce()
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
        .reduce()
    }

    /// `a + 2*P - b` (valid for all limbs `< 2^52 - 38`, i.e., all reduced `Fe8`).
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn sub(self, rhs: Self) -> Self {
        let p2_0 = _mm512_set1_epi64(((1u64 << 52) - 38) as i64);
        let p2_x = _mm512_set1_epi64(((1u64 << 52) - 2) as i64);
        Self {
            l: [
                _mm512_sub_epi64(_mm512_add_epi64(self.l[0], p2_0), rhs.l[0]),
                _mm512_sub_epi64(_mm512_add_epi64(self.l[1], p2_x), rhs.l[1]),
                _mm512_sub_epi64(_mm512_add_epi64(self.l[2], p2_x), rhs.l[2]),
                _mm512_sub_epi64(_mm512_add_epi64(self.l[3], p2_x), rhs.l[3]),
                _mm512_sub_epi64(_mm512_add_epi64(self.l[4], p2_x), rhs.l[4]),
            ],
        }
        .reduce()
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn neg(self) -> Self {
        let p2_0 = _mm512_set1_epi64(((1u64 << 52) - 38) as i64);
        let p2_x = _mm512_set1_epi64(((1u64 << 52) - 2) as i64);
        Self {
            l: [
                _mm512_sub_epi64(p2_0, self.l[0]),
                _mm512_sub_epi64(p2_x, self.l[1]),
                _mm512_sub_epi64(p2_x, self.l[2]),
                _mm512_sub_epi64(p2_x, self.l[3]),
                _mm512_sub_epi64(p2_x, self.l[4]),
            ],
        }
        .reduce()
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

    /// Fold 10-limb `(lo[0..9], hi[1..10])` (where `hi` has weight `2 * 2^{51*k}`) into 5 limbs `< 2^51`.
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn fold_51(lo: [__m512i; 10], hi: [__m512i; 10]) -> Self {
        let m51 = _mm512_set1_epi64(M51 as i64);
        let mut u = [_mm512_setzero_si512(); 10];
        let mut carry = _mm512_setzero_si512();
        for k in 0..9 {
            let v = _mm512_add_epi64(
                _mm512_add_epi64(lo[k], _mm512_slli_epi64::<1>(hi[k])),
                carry,
            );
            u[k] = _mm512_and_si512(v, m51);
            carry = _mm512_srli_epi64::<51>(v);
        }
        u[9] = _mm512_add_epi64(_mm512_slli_epi64::<1>(hi[9]), carry);

        // Zero-IFMA fold: u[0..5] += 19 * u[5..10]
        Self {
            l: [
                _mm512_add_epi64(u[0], Self::mul19(u[5])),
                _mm512_add_epi64(u[1], Self::mul19(u[6])),
                _mm512_add_epi64(u[2], Self::mul19(u[7])),
                _mm512_add_epi64(u[3], Self::mul19(u[8])),
                _mm512_add_epi64(u[4], Self::mul19(u[9])),
            ],
        }
        .reduce()
    }

    /// 5x51 IFMA multiply: **ONLY 50 `vpmadd52` instructions** (zero IFMA reduction!).
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn mul(self, rhs: Self) -> Self {
        let z = _mm512_setzero_si512();
        let mut lo = [z; 10];
        let mut hi = [z; 10];
        let a = self.l;
        let b = rhs.l;
        macro_rules! mac {
            ($i:expr, $j:expr) => {
                lo[$i + $j] = _mm512_madd52lo_epu64(lo[$i + $j], a[$i], b[$j]);
                hi[$i + $j + 1] = _mm512_madd52hi_epu64(hi[$i + $j + 1], a[$i], b[$j]);
            };
        }
        mac!(0, 0); mac!(0, 1); mac!(0, 2); mac!(0, 3); mac!(0, 4);
        mac!(1, 0); mac!(1, 1); mac!(1, 2); mac!(1, 3); mac!(1, 4);
        mac!(2, 0); mac!(2, 1); mac!(2, 2); mac!(2, 3); mac!(2, 4);
        mac!(3, 0); mac!(3, 1); mac!(3, 2); mac!(3, 3); mac!(3, 4);
        mac!(4, 0); mac!(4, 1); mac!(4, 2); mac!(4, 3); mac!(4, 4);
        Self::fold_51(lo, hi)
    }

    /// 5x51 IFMA squaring: **ONLY 30 `vpmadd52` instructions**!
    /// Because limbs are <= 51 bits, `2 * a[i]` is <= 52 bits — fits directly in `vpmadd52`!
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn sqr(self) -> Self {
        let z = _mm512_setzero_si512();
        let mut lo = [z; 10];
        let mut hi = [z; 10];
        let a = self.l;
        let d0 = _mm512_slli_epi64::<1>(a[0]);
        let d1 = _mm512_slli_epi64::<1>(a[1]);
        let d2 = _mm512_slli_epi64::<1>(a[2]);
        let d3 = _mm512_slli_epi64::<1>(a[3]);
        macro_rules! mac {
            ($k:expr, $x:expr, $y:expr) => {
                lo[$k] = _mm512_madd52lo_epu64(lo[$k], $x, $y);
                hi[$k + 1] = _mm512_madd52hi_epu64(hi[$k + 1], $x, $y);
            };
        }
        mac!(0, a[0], a[0]);
        mac!(1, d0, a[1]);
        mac!(2, d0, a[2]); mac!(2, a[1], a[1]);
        mac!(3, d0, a[3]); mac!(3, d1, a[2]);
        mac!(4, d0, a[4]); mac!(4, d1, a[3]); mac!(4, a[2], a[2]);
        mac!(5, d1, a[4]); mac!(5, d2, a[3]);
        mac!(6, d2, a[4]); mac!(6, a[3], a[3]);
        mac!(7, d3, a[4]);
        mac!(8, a[4], a[4]);
        Self::fold_51(lo, hi)
    }
}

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

#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
#[inline(never)]
unsafe fn fe16_sqr_n_inplace(x: &mut Fe16, n: usize) {
    let mut a = x.a;
    let mut b = x.b;
    for _ in 0..n {
        a = a.sqr();
        b = b.sqr();
    }
    x.a = a;
    x.b = b;
}

impl Fe16 {
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn zero() -> Self {
        Self { a: Fe8::zero(), b: Fe8::zero() }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn one() -> Self {
        Self { a: Fe8::one(), b: Fe8::one() }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn from_const(c: [u64; 5]) -> Self {
        Self { a: Fe8::from_const(c), b: Fe8::from_const(c) }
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
    unsafe fn sqr_n(&self, n: usize) -> Self {
        let mut v = *self;
        fe16_sqr_n_inplace(&mut v, n);
        v
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn add(&self, rhs: &Self) -> Self {
        Self { a: self.a.add(rhs.a), b: self.b.add(rhs.b) }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn dbl(&self) -> Self {
        Self { a: self.a.dbl(), b: self.b.dbl() }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn sub(&self, rhs: &Self) -> Self {
        Self { a: self.a.sub(rhs.a), b: self.b.sub(rhs.b) }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn neg(&self) -> Self {
        Self { a: self.a.neg(), b: self.b.neg() }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn blend(&self, other: &Self, ma: __mmask8, mb: __mmask8) -> Self {
        Self { a: self.a.blend(other.a, ma), b: self.b.blend(other.b, mb) }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn is_zero_masks(&self) -> (__mmask8, __mmask8) {
        (self.a.is_zero_mask(), self.b.is_zero_mask())
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn is_odd_masks(&self) -> (__mmask8, __mmask8) {
        (self.a.is_odd_mask(), self.b.is_odd_mask())
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline(never)]
    unsafe fn pow_p58(&self) -> Self {
        let t0 = self.sqr();
        let t1 = t0.sqr_n(2);
        let t1 = self.mul(&t1);
        let t0 = t0.mul(&t1);
        let t0 = t0.sqr();
        let t0 = t1.mul(&t0);
        let t1 = t0.sqr_n(5);
        let t0 = t1.mul(&t0);
        let t1 = t0.sqr_n(10);
        let t1 = t1.mul(&t0);
        let t2 = t1.sqr_n(20);
        let t1 = t2.mul(&t1);
        let t1 = t1.sqr_n(10);
        let t0 = t1.mul(&t0);
        let t1 = t0.sqr_n(50);
        let t1 = t1.mul(&t0);
        let t2 = t1.sqr_n(100);
        let t1 = t2.mul(&t1);
        let t1 = t1.sqr_n(50);
        let t0 = t1.mul(&t0);
        let t0 = t0.sqr_n(2);
        t0.mul(self)
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Ext16 {
    x: Fe16,
    y: Fe16,
    z: Fe16,
    t: Fe16,
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ProjNiels16 {
    ypx: Fe16,
    ymx: Fe16,
    z2: Fe16,
    t2d: Fe16,
}

impl Ext16 {
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn identity() -> Self {
        Self {
            x: Fe16::zero(),
            y: Fe16::one(),
            z: Fe16::one(),
            t: Fe16::zero(),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline]
    unsafe fn to_proj_niels(&self, d2: &Fe16) -> ProjNiels16 {
        ProjNiels16 {
            ypx: self.y.add(&self.x),
            ymx: self.y.sub(&self.x),
            z2: self.z.dbl(),
            t2d: self.t.mul(d2),
        }
    }

    /// Complete 16-way doubling (`dbl-2008-hwcd`: 4M + 4S).
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline(never)]
    unsafe fn dbl_inplace(&mut self) {
        let a = self.x.sqr();
        let b = self.y.sqr();
        let c = self.z.sqr().dbl();
        let h = a.add(&b);
        let e = self.x.add(&self.y).sqr().sub(&h);
        let g = b.sub(&a);
        let f = c.sub(&g);
        self.x = e.mul(&f);
        self.y = g.mul(&h);
        self.z = f.mul(&g);
        self.t = e.mul(&h);
    }

    /// Complete 16-way mixed affine Niels addition (`7M`) with masked lane skip.
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline(never)]
    unsafe fn add_affine_niels_masked(
        &mut self,
        ypx2: &Fe16,
        ymx2: &Fe16,
        t2d2: &Fe16,
        act_a: __mmask8,
        act_b: __mmask8,
    ) {
        if (act_a | act_b) == 0 {
            return;
        }
        let a = self.y.sub(&self.x).mul(ymx2);
        let b = self.y.add(&self.x).mul(ypx2);
        let c = self.t.mul(t2d2);
        let d = self.z.dbl();
        let e = b.sub(&a);
        let f = d.sub(&c);
        let g = d.add(&c);
        let h = b.add(&a);
        let nx = e.mul(&f);
        let ny = g.mul(&h);
        let nz = f.mul(&g);
        let nt = e.mul(&h);
        self.x = self.x.blend(&nx, act_a, act_b);
        self.y = self.y.blend(&ny, act_a, act_b);
        self.z = self.z.blend(&nz, act_a, act_b);
        self.t = self.t.blend(&nt, act_a, act_b);
    }

    /// Complete 16-way projective Niels addition (`8M`) with masked lane skip.
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    #[inline(never)]
    unsafe fn add_proj_niels_masked(
        &mut self,
        q: &ProjNiels16,
        act_a: __mmask8,
        act_b: __mmask8,
    ) {
        if (act_a | act_b) == 0 {
            return;
        }
        let a = self.y.sub(&self.x).mul(&q.ymx);
        let b = self.y.add(&self.x).mul(&q.ypx);
        let c = self.t.mul(&q.t2d);
        let d = self.z.mul(&q.z2);
        let e = b.sub(&a);
        let f = d.sub(&c);
        let g = d.add(&c);
        let h = b.add(&a);
        let nx = e.mul(&f);
        let ny = g.mul(&h);
        let nz = f.mul(&g);
        let nt = e.mul(&h);
        self.x = self.x.blend(&nx, act_a, act_b);
        self.y = self.y.blend(&ny, act_a, act_b);
        self.z = self.z.blend(&nz, act_a, act_b);
        self.t = self.t.blend(&nt, act_a, act_b);
    }
}

/// 16-way IFMA Ed25519 decompression (zero inversions). Returns `(x, y, valid_mask_u16)`.
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
#[inline(never)]
unsafe fn decompress_x16(encoded: &[[u8; 32]; 16]) -> (Fe16, Fe16, u16) {
    let mut y_arr = [[0u64; 5]; 16];
    let mut sign_a = 0u8;
    let mut sign_b = 0u8;
    let mut canon_mask = 0u16;

    for i in 0..16 {
        let b = &encoded[i];
        let sign = (b[31] >> 7) != 0;
        if sign {
            if i < 8 {
                sign_a |= 1u8 << i;
            } else {
                sign_b |= 1u8 << (i - 8);
            }
        }
        let w0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(b[24..32].try_into().unwrap()) & 0x7FFF_FFFF_FFFF_FFFF;
        let ok_y = !(w3 == 0x7FFF_FFFF_FFFF_FFFF
            && w2 == 0xFFFF_FFFF_FFFF_FFFF
            && w1 == 0xFFFF_FFFF_FFFF_FFFF
            && w0 >= 0xFFFF_FFFF_FFFF_FFED);
        if ok_y {
            canon_mask |= 1u16 << i;
            y_arr[i] = [
                w0 & M51,
                ((w0 >> 51) | (w1 << 13)) & M51,
                ((w1 >> 38) | (w2 << 26)) & M51,
                ((w2 >> 25) | (w3 << 39)) & M51,
                (w3 >> 12) & M51,
            ];
        } else {
            y_arr[i] = [1, 0, 0, 0, 0];
        }
    }

    let y = Fe16 {
        a: Fe8::from_8x5u64(&y_arr[0..8].try_into().unwrap()),
        b: Fe8::from_8x5u64(&y_arr[8..16].try_into().unwrap()),
    };
    let one = Fe16::one();
    let d = Fe16::from_const(D51);
    let sqrt_m1 = Fe16::from_const(SQRT_M1_51);

    let y2 = y.sqr();
    let u = y2.sub(&one);
    let v = d.mul(&y2).add(&one);
    let v3 = v.sqr().mul(&v);
    let v7 = v3.sqr().mul(&v);
    let mut x = u.mul(&v3).mul(&u.mul(&v7).pow_p58());

    let vx2 = v.mul(&x.sqr());
    let (eq_pos_a, eq_pos_b) = vx2.sub(&u).is_zero_masks();
    let (eq_neg_a, eq_neg_b) = vx2.add(&u).is_zero_masks();

    // Multiply by sqrt(-1) on lanes where vx2 == -u (and vx2 != +u)
    let mul_i_a = !eq_pos_a & eq_neg_a;
    let mul_i_b = !eq_pos_b & eq_neg_b;
    let x_i = x.mul(&sqrt_m1);
    x = x.blend(&x_i, mul_i_a, mul_i_b);

    let ok_sqrt_a = eq_pos_a | eq_neg_a;
    let ok_sqrt_b = eq_pos_b | eq_neg_b;

    // Reject non-canonical negative zero (x == 0 && sign == 1); flip sign if x_odd != sign
    let (xz_a, xz_b) = x.is_zero_masks();
    let (odd_a, odd_b) = x.is_odd_masks();
    let bad_neg0_a = xz_a & sign_a;
    let bad_neg0_b = xz_b & sign_b;
    let flip_a = (odd_a ^ sign_a) & !xz_a;
    let flip_b = (odd_b ^ sign_b) & !xz_b;
    let x_neg = x.neg();
    x = x.blend(&x_neg, flip_a, flip_b);

    let ok_a = ok_sqrt_a & !bad_neg0_a;
    let ok_b = ok_sqrt_b & !bad_neg0_b;
    let valid_mask = canon_mask & ((ok_a as u16) | ((ok_b as u16) << 8));
    (x, y, valid_mask)
}

/// 100% branchless AVX-512 select from `[1A..16A]` projective Niels table.
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
#[inline]
unsafe fn select_a16_x16(
    tbl: &[ProjNiels16; 16],
    digs: &[i32; 16],
) -> (ProjNiels16, __mmask8, __mmask8) {
    let mut abs_a = [0u64; 8];
    let mut abs_b = [0u64; 8];
    let mut neg_a = 0u8;
    let mut neg_b = 0u8;
    let mut act_a = 0u8;
    let mut act_b = 0u8;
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

    let mut ypx_a = tbl[0].ypx.a;
    let mut ymx_a = tbl[0].ymx.a;
    let mut z2_a = tbl[0].z2.a;
    let mut t2d_a = tbl[0].t2d.a;
    let mut ypx_b = tbl[0].ypx.b;
    let mut ymx_b = tbl[0].ymx.b;
    let mut z2_b = tbl[0].z2.b;
    let mut t2d_b = tbl[0].t2d.b;

    for k in 1..16usize {
        let vk = _mm512_set1_epi64((k + 1) as i64);
        let ma = _mm512_cmpeq_epi64_mask(idx_a, vk);
        let mb = _mm512_cmpeq_epi64_mask(idx_b, vk);
        ypx_a = ypx_a.blend(tbl[k].ypx.a, ma);
        ymx_a = ymx_a.blend(tbl[k].ymx.a, ma);
        z2_a = z2_a.blend(tbl[k].z2.a, ma);
        t2d_a = t2d_a.blend(tbl[k].t2d.a, ma);
        ypx_b = ypx_b.blend(tbl[k].ypx.b, mb);
        ymx_b = ymx_b.blend(tbl[k].ymx.b, mb);
        z2_b = z2_b.blend(tbl[k].z2.b, mb);
        t2d_b = t2d_b.blend(tbl[k].t2d.b, mb);
    }

    // Negate lanes with neg mask: swap ypx <-> ymx and negate t2d!
    let nypx_a = ypx_a.blend(ymx_a, neg_a);
    let nymx_a = ymx_a.blend(ypx_a, neg_a);
    let nt2d_a = t2d_a.blend(t2d_a.neg(), neg_a);
    let nypx_b = ypx_b.blend(ymx_b, neg_b);
    let nymx_b = ymx_b.blend(ypx_b, neg_b);
    let nt2d_b = t2d_b.blend(t2d_b.neg(), neg_b);

    (
        ProjNiels16 {
            ypx: Fe16 { a: nypx_a, b: nypx_b },
            ymx: Fe16 { a: nymx_a, b: nymx_b },
            z2: Fe16 { a: z2_a, b: z2_b },
            t2d: Fe16 { a: nt2d_a, b: nt2d_b },
        },
        act_a,
        act_b,
    )
}

/// 100% branchless AVX-512 `vpgatherqq` from `ED25519_B_11BIT_51` for 8 lanes.
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
#[inline]
unsafe fn gather_b11_half(digs: &[i32; 8]) -> (Fe8, Fe8, Fe8, __mmask8) {
    let base = ED25519_B_11BIT_51.0.as_ptr() as *const u64;
    let mut off = [0i64; 8];
    let mut act = 0u8;
    let mut neg = 0u8;
    for i in 0..8 {
        let d = digs[i];
        let mag = d.unsigned_abs() as i64;
        off[i] = (mag - 1).max(0) * 15; // 15 u64s per Niels entry
        if d != 0 {
            act |= 1u8 << i;
        }
        if d < 0 {
            neg |= 1u8 << i;
        }
    }
    let voff = _mm512_loadu_si512(off.as_ptr() as *const _);
    let ypx = Fe8 {
        l: [
            _mm512_i64gather_epi64::<8>(voff, base.add(0) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(1) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(2) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(3) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(4) as *const _),
        ],
    };
    let ymx = Fe8 {
        l: [
            _mm512_i64gather_epi64::<8>(voff, base.add(5) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(6) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(7) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(8) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(9) as *const _),
        ],
    };
    let t2d = Fe8 {
        l: [
            _mm512_i64gather_epi64::<8>(voff, base.add(10) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(11) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(12) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(13) as *const _),
            _mm512_i64gather_epi64::<8>(voff, base.add(14) as *const _),
        ],
    };
    let nypx = ypx.blend(ymx, neg);
    let nymx = ymx.blend(ypx, neg);
    let nt2d = t2d.blend(t2d.neg(), neg);
    (nypx, nymx, nt2d, act)
}

#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
#[inline]
unsafe fn prefetch_b11(digs: &[i32; 16]) {
    let base = ED25519_B_11BIT_51.0.as_ptr() as *const u8;
    for &d in digs {
        if d != 0 {
            let off = ((d.unsigned_abs() - 1) as usize) * 120;
            _mm_prefetch::<_MM_HINT_T0>(base.add(off) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(base.add(off + 64) as *const i8);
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
    let sign = (bits >> w) as i32;
    let mask = (1u32 << w) - 1;
    let raw = (bits & mask) as i32;
    let pos = (raw + 1) >> 1;
    let neg = -(((1i32 << w) - raw) >> 1);
    let m = -sign;
    (pos & !m) | (neg & m)
}

/// 16-way AVX-512 IFMA independent per-signature Ed25519 verification.
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
pub(crate) unsafe fn verify_batch_16_ifma(
    pubkeys: &[[u8; 32]; 16],
    msgs: &[&[u8]; 16],
    sigs: &[[u8; 64]; 16],
) -> [bool; 16] {
    // 1. Parse canonical s < L and split R bytes
    let mut valid_mask = 0u16;
    let mut s_arr = [[0u64; 4]; 16];
    let mut r_bytes = [[0u8; 32]; 16];
    for i in 0..16 {
        r_bytes[i].copy_from_slice(&sigs[i][0..32]);
        let sb: &[u8; 32] = sigs[i][32..64].try_into().unwrap();
        if let Some(sv) = parse_canonical_le(sb) {
            s_arr[i] = sv;
            valid_mask |= 1u16 << i;
        }
    }

    // 2. 2x 8-way AVX-512 ZMM SHA-512(R || A || M) -> reduce mod L -> k_arr[0..16]
    let h_lo = sha512_ram_x8_avx512(
        r_bytes[0..8].try_into().unwrap(),
        pubkeys[0..8].try_into().unwrap(),
        msgs[0..8].try_into().unwrap(),
    );
    let h_hi = sha512_ram_x8_avx512(
        r_bytes[8..16].try_into().unwrap(),
        pubkeys[8..16].try_into().unwrap(),
        msgs[8..16].try_into().unwrap(),
    );
    let mut k_arr = [[0u64; 4]; 16];
    for i in 0..8 {
        k_arr[i] = reduce_512_mod_l(&h_lo[i]);
        k_arr[i + 8] = reduce_512_mod_l(&h_hi[i]);
    }

    // 3. 16-way IFMA decompression of A and R (zero inversions)
    let (ax, ay, ok_a) = decompress_x16(pubkeys);
    let (rx, ry, ok_r) = decompress_x16(&r_bytes);
    valid_mask &= ok_a & ok_r;

    // 4. Build projective Niels table for (-A) = (-ax, ay): [1(-A)..16(-A)] (15 complete adds, zero inv!)
    let d2 = Fe16::from_const(D2_51);
    let neg_ax = ax.neg();
    let a1 = Ext16 {
        x: neg_ax,
        y: ay,
        z: Fe16::one(),
        t: neg_ax.mul(&ay),
    };
    let a1_niels = a1.to_proj_niels(&d2);
    let mut a_tbl = [a1_niels; 16];
    let mut cur = a1;
    cur.dbl_inplace();
    a_tbl[1] = cur.to_proj_niels(&d2);
    for idx in 2..16 {
        cur.add_proj_niels_masked(&a1_niels, 0xFF, 0xFF);
        a_tbl[idx] = cur.to_proj_niels(&d2);
    }

    // 5. Branchless Booth digits for 253-bit scalars s (w_B = 11 -> 23 windows) & k (w_A = 5 -> 51 windows)
    // Note: max bit is 252; w=11 covers bits 0..253 (23 windows: 0, 11, ..., 242; top window 22 has bit 242..252 -> 11 bits -> signed max 1024!).
    // w=5 covers bits 0..255 (51 windows: 0, 5, ..., 250 -> top window 50 covers bits 250..252 -> signed max 16!).
    let mut b_digs = [[0i32; 16]; 23];
    for win in 0..23 {
        for i in 0..16 {
            b_digs[win][i] = booth_digit_branchless(&s_arr[i], win, 11);
        }
    }
    let mut a_digs = [[0i32; 16]; 51];
    for win in 0..51 {
        for i in 0..16 {
            a_digs[win][i] = booth_digit_branchless(&k_arr[i], win, 5);
        }
    }

    // 6. Main 251-bit double-and-add loop ([s]B + [k](-A))
    let mut acc = Ext16::identity();
    let mut b_idx = 22usize;
    let mut a_idx = 50usize;
    let mut b_bit = 22 * 11; // 242
    let mut a_bit = 50 * 5; // 250

    prefetch_b11(&b_digs[b_idx]);

    for bit in (0..=250usize).rev() {
        if bit < 250 {
            acc.dbl_inplace();
        }
        if bit == a_bit {
            let (q, act_a, act_b) = select_a16_x16(&a_tbl, &a_digs[a_idx]);
            acc.add_proj_niels_masked(&q, act_a, act_b);
            if a_idx > 0 {
                a_idx -= 1;
                a_bit -= 5;
            }
        }
        if bit == b_bit {
            if b_idx > 0 {
                prefetch_b11(&b_digs[b_idx - 1]);
            }
            let (ypx_a, ymx_a, t2d_a, act_a) = gather_b11_half(b_digs[b_idx][0..8].try_into().unwrap());
            let (ypx_b, ymx_b, t2d_b, act_b) = gather_b11_half(b_digs[b_idx][8..16].try_into().unwrap());
            let ypx = Fe16 { a: ypx_a, b: ypx_b };
            let ymx = Fe16 { a: ymx_a, b: ymx_b };
            let t2d = Fe16 { a: t2d_a, b: t2d_b };
            acc.add_affine_niels_masked(&ypx, &ymx, &t2d, act_a, act_b);
            if b_idx > 0 {
                b_idx -= 1;
                b_bit -= 11;
            }
        }
    }

    // 7. Zero-inversion projective check: Z != 0 && X == Rx * Z && Y == Ry * Z
    let (zz_a, zz_b) = acc.z.is_zero_masks();
    let (eqx_a, eqx_b) = acc.x.sub(&rx.mul(&acc.z)).is_zero_masks();
    let (eqy_a, eqy_b) = acc.y.sub(&ry.mul(&acc.z)).is_zero_masks();
    let ok_a = !zz_a & eqx_a & eqy_a;
    let ok_b = !zz_b & eqx_b & eqy_b;
    let eq_mask = (ok_a as u16) | ((ok_b as u16) << 8);
    let final_mask = valid_mask & eq_mask;

    let mut out = [false; 16];
    for i in 0..16 {
        out[i] = ((final_mask >> i) & 1) == 1;
    }
    out
}
