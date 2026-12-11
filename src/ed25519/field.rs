//! Curve25519 field arithmetic modulo `p = 2^255 - 19` in 5x51-bit limbs.

#![allow(dead_code)]

pub const M51: u64 = (1u64 << 51) - 1;

/// Twisted Edwards curve constant `d = -121665 / 121666 mod p`.
pub const D: Fe = Fe([
    0x34dca135978a3,
    0x1a8283b156ebd,
    0x5e7a26001c029,
    0x739c663a03cbb,
    0x52036cee2b6ff,
]);

/// `2 * d mod p`.
pub const D2: Fe = Fe([
    0x69b9426b2f159,
    0x35050762add7a,
    0x3cf44c0038052,
    0x6738cc7407977,
    0x2406d9dc56dff,
]);

/// `sqrt(-1) = 2^((p - 1) / 4) mod p`.
pub const SQRT_M1: Fe = Fe([
    0x61b274a0ea0b0,
    0xd5a5fc8f189d,
    0x7ef5e9cbd0c60,
    0x78595a6804c9e,
    0x2b8324804fc1d,
]);

/// Field element modulo `2^255 - 19` in 5x51-bit limbs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fe(pub [u64; 5]);

impl PartialEq for Fe {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.canonical() == other.canonical()
    }
}
impl Eq for Fe {}

impl Fe {
    pub const ZERO: Self = Self([0; 5]);
    pub const ONE: Self = Self([1, 0, 0, 0, 0]);

    #[inline(always)]
    fn reduce(mut l: [u64; 5]) -> Self {
        let mut c = 0u64;
        for i in 0..5 {
            let v = l[i] + c;
            l[i] = v & M51;
            c = v >> 51;
        }
        l[0] += c * 19;
        let c0 = l[0] >> 51;
        l[0] &= M51;
        l[1] += c0;
        Self(l)
    }

    #[inline]
    pub fn canonical(self) -> [u64; 5] {
        let mut l = Self::reduce(self.0).0;
        let mut q = (l[0] + 19) >> 51;
        q = (l[1] + q) >> 51;
        q = (l[2] + q) >> 51;
        q = (l[3] + q) >> 51;
        q = (l[4] + q) >> 51;
        if q != 0 {
            l[0] += 19;
            for i in 0..5 {
                let c = l[i] >> 51;
                l[i] &= M51;
                if i + 1 < 5 {
                    l[i + 1] += c;
                }
            }
        }
        l
    }

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        let c = self.canonical();
        (c[0] | c[1] | c[2] | c[3] | c[4]) == 0
    }

    #[inline(always)]
    pub fn is_odd(self) -> bool {
        (self.canonical()[0] & 1) == 1
    }

    /// Decode canonical Ed25519 y-coordinate from 32 little-endian bytes (masking bit 255).
    /// Returns `None` if `y >= p` (non-canonical encoding per RFC 8032).
    #[inline]
    pub fn from_ed25519_y(bytes: &[u8; 32]) -> Option<(Self, bool)> {
        let sign = (bytes[31] >> 7) != 0;
        let w0 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) & 0x7FFF_FFFF_FFFF_FFFF;
        // Reject y >= 2^255 - 19
        if w3 == 0x7FFF_FFFF_FFFF_FFFF
            && w2 == 0xFFFF_FFFF_FFFF_FFFF
            && w1 == 0xFFFF_FFFF_FFFF_FFFF
            && w0 >= 0xFFFF_FFFF_FFFF_FFED
        {
            return None;
        }
        let l = [
            w0 & M51,
            ((w0 >> 51) | (w1 << 13)) & M51,
            ((w1 >> 38) | (w2 << 26)) & M51,
            ((w2 >> 25) | (w3 << 39)) & M51,
            (w3 >> 12) & M51,
        ];
        Some((Self(l), sign))
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        Self::reduce([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    #[inline(always)]
    pub fn double(self) -> Self {
        self.add(self)
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        Self::reduce([
            self.0[0] + ((1u64 << 52) - 38) - rhs.0[0],
            self.0[1] + ((1u64 << 52) - 2) - rhs.0[1],
            self.0[2] + ((1u64 << 52) - 2) - rhs.0[2],
            self.0[3] + ((1u64 << 52) - 2) - rhs.0[3],
            self.0[4] + ((1u64 << 52) - 2) - rhs.0[4],
        ])
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let b1_19 = (b[1] * 19) as u128;
        let b2_19 = (b[2] * 19) as u128;
        let b3_19 = (b[3] * 19) as u128;
        let b4_19 = (b[4] * 19) as u128;

        let a0 = a[0] as u128;
        let a1 = a[1] as u128;
        let a2 = a[2] as u128;
        let a3 = a[3] as u128;
        let a4 = a[4] as u128;
        let b0 = b[0] as u128;
        let b1 = b[1] as u128;
        let b2 = b[2] as u128;
        let b3 = b[3] as u128;
        let b4 = b[4] as u128;

        let t0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let t1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let t2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let t4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        let r0 = (t0 as u64) & M51;
        let t1 = t1 + (t0 >> 51);
        let r1 = (t1 as u64) & M51;
        let t2 = t2 + (t1 >> 51);
        let r2 = (t2 as u64) & M51;
        let t3 = t3 + (t2 >> 51);
        let r3 = (t3 as u64) & M51;
        let t4 = t4 + (t3 >> 51);
        let r4 = (t4 as u64) & M51;
        let c = (t4 >> 51) as u64;
        let r0 = r0 + c * 19;
        let r1 = r1 + (r0 >> 51);
        let r0 = r0 & M51;
        Self([r0, r1, r2, r3, r4])
    }

    #[inline(always)]
    pub fn sqr(self) -> Self {
        let a = self.0;
        let a0 = a[0] as u128;
        let a1 = a[1] as u128;
        let a2 = a[2] as u128;
        let a3 = a[3] as u128;
        let a4 = a[4] as u128;
        let a0_2 = a0 * 2;
        let a1_2 = a1 * 2;
        let a1_38 = a1 * 38;
        let a2_38 = a2 * 38;
        let a3_19 = a3 * 19;
        let a3_38 = a3 * 38;
        let a4_19 = a4 * 19;

        let t0 = a0 * a0 + a1_38 * a4 + a2_38 * a3;
        let t1 = a0_2 * a1 + a2_38 * a4 + a3_19 * a3;
        let t2 = a0_2 * a2 + a1 * a1 + a3_38 * a4;
        let t3 = a0_2 * a3 + a1_2 * a2 + a4_19 * a4;
        let t4 = a0_2 * a4 + a1_2 * a3 + a2 * a2;

        let r0 = (t0 as u64) & M51;
        let t1 = t1 + (t0 >> 51);
        let r1 = (t1 as u64) & M51;
        let t2 = t2 + (t1 >> 51);
        let r2 = (t2 as u64) & M51;
        let t3 = t3 + (t2 >> 51);
        let r3 = (t3 as u64) & M51;
        let t4 = t4 + (t3 >> 51);
        let r4 = (t4 as u64) & M51;
        let c = (t4 >> 51) as u64;
        let r0 = r0 + c * 19;
        let r1 = r1 + (r0 >> 51);
        let r0 = r0 & M51;
        Self([r0, r1, r2, r3, r4])
    }

    #[inline(always)]
    pub fn sqr_n(mut self, n: usize) -> Self {
        for _ in 0..n {
            self = self.sqr();
        }
        self
    }

    /// Compute `self^((p - 5) / 8) = self^(2^252 - 3)` using the optimal 250S + 11M addition chain.
    #[inline]
    pub fn pow_p58(self) -> Self {
        let t0 = self.sqr();
        let t1 = t0.sqr_n(2);
        let t1 = self.mul(t1);
        let t0 = t0.mul(t1);
        let t0 = t0.sqr();
        let t0 = t1.mul(t0);
        let t1 = t0.sqr_n(5);
        let t0 = t1.mul(t0);
        let t1 = t0.sqr_n(10);
        let t1 = t1.mul(t0);
        let t2 = t1.sqr_n(20);
        let t1 = t2.mul(t1);
        let t1 = t1.sqr_n(10);
        let t0 = t1.mul(t0);
        let t1 = t0.sqr_n(50);
        let t1 = t1.mul(t0);
        let t2 = t1.sqr_n(100);
        let t1 = t2.mul(t1);
        let t1 = t1.sqr_n(50);
        let t0 = t1.mul(t0);
        let t0 = t0.sqr_n(2);
        t0.mul(self)
    }
}
