//! NIST P-256 (`secp256r1`) scalar arithmetic modulo group order `n`.

#![allow(dead_code)]

use crate::safegcd::{self, ModInfo};

/// P-256 group order `n`.
pub const N: [u64; 4] = [
    0xF3B9_CAC2_FC63_2551,
    0xBCE6_FAAD_A717_9E84,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
];

/// `-N^-1 mod 2^64`.
const N0_INV: u64 = 0xCCD1_C8AA_EE00_BC4F;

/// `R^2 = 2^512 mod n`.
const R2_MOD_N: [u64; 4] = [
    0x8324_4C95_BE79_EEA2,
    0x4699_799C_49BD_6FA6,
    0x2845_B239_2B6B_EC59,
    0x66E1_2D94_F3D9_5620,
];

/// `p - n` (little-endian 4x64): used for projective `R.x mod n == r` overflow check.
pub const P_MINUS_N: [u64; 4] = [
    0x0C46_353D_039C_DAAE,
    0x4319_0553_58E8_617B,
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0000,
];

const MODINFO_N: ModInfo = ModInfo::new(N);

/// Canonical scalar in `[0, n)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Scalar(pub [u64; 4]);

#[inline(always)]
fn cmp_ge(a: [u64; 4], b: [u64; 4]) -> bool {
    if a[3] != b[3] {
        return a[3] > b[3];
    }
    if a[2] != b[2] {
        return a[2] > b[2];
    }
    if a[1] != b[1] {
        return a[1] > b[1];
    }
    a[0] >= b[0]
}

#[inline(always)]
fn sub_n_if_ge(a: [u64; 4], carry: bool) -> [u64; 4] {
    let (d0, b0) = a[0].overflowing_sub(N[0]);
    let (d1, b1a) = a[1].overflowing_sub(N[1]);
    let (d1, b1b) = d1.overflowing_sub(b0 as u64);
    let b1 = b1a || b1b;
    let (d2, b2a) = a[2].overflowing_sub(N[2]);
    let (d2, b2b) = d2.overflowing_sub(b1 as u64);
    let b2 = b2a || b2b;
    let (d3, b3a) = a[3].overflowing_sub(N[3]);
    let (d3, b3b) = d3.overflowing_sub(b2 as u64);
    if carry || !(b3a || b3b) {
        [d0, d1, d2, d3]
    } else {
        a
    }
}

/// Montgomery multiply modulo `n`: `a * b * 2^-256 mod n`.
#[inline]
fn mont_mul_n(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut t = [0u128; 9];
    for i in 0..4 {
        let ai = a[i] as u128;
        let mut c = 0u128;
        for j in 0..4 {
            let v = t[i + j] + ai * (b[j] as u128) + c;
            t[i + j] = v & 0xFFFF_FFFF_FFFF_FFFF;
            c = v >> 64;
        }
        t[i + 4] += c;
    }
    for i in 0..4 {
        let q = (t[i] as u64).wrapping_mul(N0_INV) as u128;
        let mut c = 0u128;
        for j in 0..4 {
            let v = t[i + j] + q * (N[j] as u128) + c;
            t[i + j] = v & 0xFFFF_FFFF_FFFF_FFFF;
            c = v >> 64;
        }
        let mut k = i + 4;
        while c > 0 {
            let v = t[k] + c;
            t[k] = v & 0xFFFF_FFFF_FFFF_FFFF;
            c = v >> 64;
            k += 1;
        }
    }
    sub_n_if_ge([t[4] as u64, t[5] as u64, t[6] as u64, t[7] as u64], t[8] != 0)
}

impl Scalar {
    pub const ZERO: Self = Self([0; 4]);
    pub const ONE: Self = Self([1, 0, 0, 0]);

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    /// Parse big-endian 32 bytes strictly in `[1, n - 1]` (for `r` and `s`).
    #[inline]
    pub fn from_be_bytes_nonzero(bytes: &[u8; 32]) -> Option<Self> {
        let w = [
            u64::from_be_bytes(bytes[24..32].try_into().unwrap()),
            u64::from_be_bytes(bytes[16..24].try_into().unwrap()),
            u64::from_be_bytes(bytes[8..16].try_into().unwrap()),
            u64::from_be_bytes(bytes[0..8].try_into().unwrap()),
        ];
        if (w[0] | w[1] | w[2] | w[3]) == 0 || cmp_ge(w, N) {
            return None;
        }
        Some(Self(w))
    }

    /// Parse arbitrary 32-byte message hash and reduce modulo `n` (`2^256 < 2n`, so at most one sub).
    #[inline]
    pub fn from_be_bytes_reduced(bytes: &[u8; 32]) -> Self {
        let w = [
            u64::from_be_bytes(bytes[24..32].try_into().unwrap()),
            u64::from_be_bytes(bytes[16..24].try_into().unwrap()),
            u64::from_be_bytes(bytes[8..16].try_into().unwrap()),
            u64::from_be_bytes(bytes[0..8].try_into().unwrap()),
        ];
        Self(sub_n_if_ge(w, false))
    }

    /// Multiply two canonical scalars modulo `n`.
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        let a_mont = mont_mul_n(self.0, R2_MOD_N);
        Self(mont_mul_n(a_mont, rhs.0))
    }

    /// Invert a nonzero scalar modulo `n` via SafeGCD.
    #[inline]
    pub fn invert(self) -> Self {
        Self(safegcd::invert_var(self.0, &MODINFO_N))
    }

    /// Returns `Some(self + n)` if `self < p - n`, else `None`.
    #[inline(always)]
    pub fn add_n_if_lt_p(self) -> Option<[u64; 4]> {
        if cmp_ge(self.0, P_MINUS_N) {
            return None;
        }
        let (s0, c0) = self.0[0].overflowing_add(N[0]);
        let (s1, c1a) = self.0[1].overflowing_add(N[1]);
        let (s1, c1b) = s1.overflowing_add(c0 as u64);
        let c1 = c1a || c1b;
        let (s2, c2a) = self.0[2].overflowing_add(N[2]);
        let (s2, c2b) = s2.overflowing_add(c1 as u64);
        let c2 = c2a || c2b;
        let s3 = self.0[3].wrapping_add(N[3]).wrapping_add(c2 as u64);
        Some([s0, s1, s2, s3])
    }
}
