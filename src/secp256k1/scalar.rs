//! secp256k1 scalar field F_n, GLV lambda decomposition, and fast ctz wNAF recoding.

#![allow(dead_code)]
/// Group order n = 2^256 - NC.
pub const N: [u64; 4] = [
    0xBFD25E8CD0364141,
    0xBAAEDCE6AF48A03B,
    0xFFFFFFFFFFFFFFFE,
    0xFFFFFFFFFFFFFFFF,
];

/// 2^256 - n (129-bit folding constant: [NC0, NC1, 1, 0]).
pub const NC0: u64 = 0x402DA1732FC9BEBF;
pub const NC1: u64 = 0x4551231950B75FC4;

/// Half of n (for EIP-2 low-s check).
pub const N_HALF: [u64; 4] = [
    0xDFE92F46681B20A0,
    0x5D576E7357A4501D,
    0xFFFFFFFFFFFFFFFF,
    0x7FFFFFFFFFFFFFFF,
];

/// p - n (for recovery_id >= 2: r + n < p iff r < p - n).
pub const P_MINUS_N: [u64; 4] = [
    0x402DA1722FC9BAAE,
    0x4551231950B75FC4,
    0x0000000000000001,
    0x0000000000000000,
];

// Exact libsecp256k1 GLV decomposition constants (k = k1 + k2 * lambda mod n):
// lambda = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72
const MINUS_B1: [u64; 2] = [0x6F547FA90ABFE4C3, 0xE4437ED6010E8828];
const B2: [u64; 2] = [0xE86C90E49284EB15, 0x3086D221A7D46BCD];
const G1: [u64; 4] = [
    0xE893209A45DBB031,
    0x3DAA8A1471E8CA7F,
    0xE86C90E49284EB15,
    0x3086D221A7D46BCD,
];
const G2: [u64; 4] = [
    0x1571B4AE8AC47F71,
    0x221208AC9DF506C6,
    0x6F547FA90ABFE4C4,
    0xE4437ED6010E8828,
];
const LAMBDA: Scalar = Scalar([
    0xDF02967C1B23BD72,
    0x122E22EA20816678,
    0xA5261C028812645A,
    0x5363AD4CC05C30E0,
]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scalar(pub [u64; 4]);

#[derive(Clone, Copy, Debug)]
pub struct SignedHalf {
    /// Magnitude (< 2^129, stored as 3 u64 limbs where mag[2] <= 1).
    pub mag: [u64; 3],
    pub neg: bool,
}

#[inline(always)]
fn ge_u256(a: [u64; 4], b: [u64; 4]) -> bool {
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
fn sub_u256(a: [u64; 4], b: [u64; 4]) -> ([u64; 4], bool) {
    let mut r = [0u64; 4];
    let mut borrow = 0u128;
    for i in 0..4 {
        let d = (a[i] as u128)
            .wrapping_sub(b[i] as u128)
            .wrapping_sub(borrow);
        r[i] = d as u64;
        borrow = (d >> 127) & 1;
    }
    (r, borrow != 0)
}

#[inline(always)]
fn add_u256(a: [u64; 4], b: [u64; 4]) -> ([u64; 4], bool) {
    let mut r = [0u64; 4];
    let mut c = 0u128;
    for i in 0..4 {
        let s = a[i] as u128 + b[i] as u128 + c;
        r[i] = s as u64;
        c = s >> 64;
    }
    (r, c != 0)
}

impl Scalar {
    pub const ZERO: Self = Self([0, 0, 0, 0]);
    pub const ONE: Self = Self([1, 0, 0, 0]);

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline(always)]
    pub fn from_be_bytes_canonical(bytes: &[u8; 32]) -> Option<Self> {
        let w = [
            u64::from_be_bytes(bytes[24..32].try_into().unwrap()),
            u64::from_be_bytes(bytes[16..24].try_into().unwrap()),
            u64::from_be_bytes(bytes[8..16].try_into().unwrap()),
            u64::from_be_bytes(bytes[0..8].try_into().unwrap()),
        ];
        if ge_u256(w, N) {
            return None;
        }
        Some(Self(w))
    }

    #[inline(always)]
    pub fn from_be_bytes_reduce(bytes: &[u8; 32]) -> Self {
        let w = [
            u64::from_be_bytes(bytes[24..32].try_into().unwrap()),
            u64::from_be_bytes(bytes[16..24].try_into().unwrap()),
            u64::from_be_bytes(bytes[8..16].try_into().unwrap()),
            u64::from_be_bytes(bytes[0..8].try_into().unwrap()),
        ];
        if ge_u256(w, N) {
            Self(sub_u256(w, N).0)
        } else {
            Self(w)
        }
    }

    #[inline(always)]
    pub fn is_high(self) -> bool {
        ge_u256(self.0, [N_HALF[0] + 1, N_HALF[1], N_HALF[2], N_HALF[3]])
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        if self.is_zero() {
            Self::ZERO
        } else {
            Self(sub_u256(N, self.0).0)
        }
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        let (sum, carry) = add_u256(self.0, rhs.0);
        if carry || ge_u256(sum, N) {
            Self(sub_u256(sum, N).0)
        } else {
            Self(sum)
        }
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        let (diff, borrow) = sub_u256(self.0, rhs.0);
        if borrow {
            Self(add_u256(diff, N).0)
        } else {
            Self(diff)
        }
    }

    /// Multiply two canonical scalars mod `n` using exact 512-bit reduction (`2^256 ≡ NC`).
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        let l = mul_wide_4x4(self.0, rhs.0);
        reduce_512_mod_n(l)
    }

    /// GLV decomposition: `self ≡ r1 + r2 * lambda (mod n)` with `|r1|, |r2| < 2^128`.
    #[inline]
    pub fn split_lambda(self) -> (SignedHalf, SignedHalf) {
        let c1 = mul_shift_384(self.0, G1);
        let c2 = mul_shift_384(self.0, G2);
        // c1, c2 < 2^129 and MINUS_B1, B2 < 2^128, so 2x2 mul (only 4 muls!) when c[2]==0.
        let p1 = if c1[2] == 0 {
            mul_128x128_mod_n([c1[0], c1[1]], MINUS_B1)
        } else {
            Scalar(c1).mul(Scalar([MINUS_B1[0], MINUS_B1[1], 0, 0]))
        };
        let p2 = if c2[2] == 0 {
            mul_128x128_mod_n([c2[0], c2[1]], B2)
        } else {
            Scalar(c2).mul(Scalar([B2[0], B2[1], 0, 0]))
        };
        let r2_sc = p1.sub(p2);
        // r2_h has magnitude < 2^128, so r2 * LAMBDA is a 2x4 mul (only 8 muls!) instead of 4x4!
        let r2_h = scalar_to_signed_half(r2_sc);
        let r2_lam = if r2_h.mag[2] == 0 {
            let prod = mul_128x256_mod_n([r2_h.mag[0], r2_h.mag[1]], LAMBDA.0);
            if r2_h.neg { prod.neg() } else { prod }
        } else {
            r2_sc.mul(LAMBDA)
        };
        let r1_sc = self.sub(r2_lam);

        (scalar_to_signed_half(r1_sc), r2_h)
    }
}

#[inline(always)]
fn scalar_to_signed_half(s: Scalar) -> SignedHalf {
    if s.is_high() {
        let neg = s.neg();
        SignedHalf {
            mag: [neg.0[0], neg.0[1], neg.0[2]],
            neg: true,
        }
    } else {
        SignedHalf {
            mag: [s.0[0], s.0[1], s.0[2]],
            neg: false,
        }
    }
}

#[inline(always)]
fn mul_128x128_mod_n(a: [u64; 2], b: [u64; 2]) -> Scalar {
    let p00 = (a[0] as u128) * (b[0] as u128);
    let p01 = (a[0] as u128) * (b[1] as u128);
    let p10 = (a[1] as u128) * (b[0] as u128);
    let p11 = (a[1] as u128) * (b[1] as u128);
    let w0 = p00 as u64;
    let c1 = (p00 >> 64) + (p01 as u64 as u128) + (p10 as u64 as u128);
    let w1 = c1 as u64;
    let c2 = (c1 >> 64) + (p01 >> 64) + (p10 >> 64) + (p11 as u64 as u128);
    let w2 = c2 as u64;
    let w3 = ((c2 >> 64) + (p11 >> 64)) as u64;
    let w = [w0, w1, w2, w3];
    if ge_u256(w, N) {
        Scalar(sub_u256(w, N).0)
    } else {
        Scalar(w)
    }
}

#[inline(always)]
fn mul_128x256_mod_n(a: [u64; 2], b: [u64; 4]) -> Scalar {
    let mut l = [0u64; 8];
    let mut c = 0u128;
    for j in 0..4 {
        let v = (a[0] as u128) * (b[j] as u128) + c;
        l[j] = v as u64;
        c = v >> 64;
    }
    l[4] = c as u64;
    c = 0;
    for j in 0..4 {
        let v = l[1 + j] as u128 + (a[1] as u128) * (b[j] as u128) + c;
        l[1 + j] = v as u64;
        c = v >> 64;
    }
    l[5] = c as u64;
    reduce_512_mod_n(l)
}

#[inline(always)]
fn mul_wide_4x4(a: [u64; 4], b: [u64; 4]) -> [u64; 8] {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2", target_feature = "adx"))]
    {
        let mut out = [0u64; 8];
        unsafe {
            core::arch::asm!(
                "mov rdx, [rsi]",
                "mulx r9, r8, [rdi]",
                "mulx r10, rax, [rdi + 8]",
                "add r9, rax",
                "mulx r11, rax, [rdi + 16]",
                "adc r10, rax",
                "mulx r12, rax, [rdi + 24]",
                "adc r11, rax",
                "adc r12, 0",

                "xor eax, eax",
                "mov rdx, [rsi + 8]",
                "mulx rcx, rax, [rdi]",
                "adcx r9, rax",
                "adox r10, rcx",
                "mulx rcx, rax, [rdi + 8]",
                "adcx r10, rax",
                "adox r11, rcx",
                "mulx rcx, rax, [rdi + 16]",
                "adcx r11, rax",
                "adox r12, rcx",
                "mulx r13, rax, [rdi + 24]",
                "adcx r12, rax",
                "mov eax, 0",
                "adox r13, rax",
                "adcx r13, rax",

                "xor eax, eax",
                "mov rdx, [rsi + 16]",
                "mulx rcx, rax, [rdi]",
                "adcx r10, rax",
                "adox r11, rcx",
                "mulx rcx, rax, [rdi + 8]",
                "adcx r11, rax",
                "adox r12, rcx",
                "mulx rcx, rax, [rdi + 16]",
                "adcx r12, rax",
                "adox r13, rcx",
                "mulx r14, rax, [rdi + 24]",
                "adcx r13, rax",
                "mov eax, 0",
                "adox r14, rax",
                "adcx r14, rax",

                "xor eax, eax",
                "mov rdx, [rsi + 24]",
                "mulx rcx, rax, [rdi]",
                "adcx r11, rax",
                "adox r12, rcx",
                "mulx rcx, rax, [rdi + 8]",
                "adcx r12, rax",
                "adox r13, rcx",
                "mulx rcx, rax, [rdi + 16]",
                "adcx r13, rax",
                "adox r14, rcx",
                "mulx r15, rax, [rdi + 24]",
                "adcx r14, rax",
                "mov eax, 0",
                "adox r15, rax",
                "adcx r15, rax",

                "vmovq rdi, {out_xmm}",
                "mov [rdi], r8",
                "mov [rdi + 8], r9",
                "mov [rdi + 16], r10",
                "mov [rdi + 24], r11",
                "mov [rdi + 32], r12",
                "mov [rdi + 40], r13",
                "mov [rdi + 48], r14",
                "mov [rdi + 56], r15",
                inout("rdi") a.as_ptr() => _,
                in("rsi") b.as_ptr(),
                out_xmm = in(xmm_reg) out.as_mut_ptr() as usize,
                out("rax") _,
                out("rcx") _,
                out("rdx") _,
                out("r8") _,
                out("r9") _,
                out("r10") _,
                out("r11") _,
                out("r12") _,
                out("r13") _,
                out("r14") _,
                out("r15") _,
                options(nostack),
            );
        }
        return out;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2", target_feature = "adx")))]
    {
        let mut prod = [0u64; 8];
        for i in 0..4 {
            let mut c = 0u128;
            for j in 0..4 {
                let v = prod[i + j] as u128 + (a[i] as u128) * (b[j] as u128) + c;
                prod[i + j] = v as u64;
                c = v >> 64;
            }
            prod[i + 4] = c as u64;
        }
        prod
    }
}

/// Computes `round(a * b / 2^384)` (identical to `libsecp256k1`'s `scalar_mul_shift_var` with shift=384).
#[inline(always)]
fn mul_shift_384(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let l = mul_wide_4x4(a, b);
    // Bit 383 is the MSB of l[5].
    let round = (l[5] >> 63) as u128;
    let s0 = l[6] as u128 + round;
    let s1 = l[7] as u128 + (s0 >> 64);
    [s0 as u64, s1 as u64, (s1 >> 64) as u64, 0]
}

/// Exact reduction of 512-bit `l` modulo `n = 2^256 - NC` (`NC = [NC0, NC1, 1, 0]`).
/// Follows `libsecp256k1`'s `secp256k1_scalar_reduce_512`.
#[inline(always)]
fn reduce_512_mod_n(l: [u64; 8]) -> Scalar {
    let n0 = l[4] as u128;
    let n1 = l[5] as u128;
    let n2 = l[6] as u128;
    let n3 = l[7] as u128;

    let nc0 = NC0 as u128;
    let nc1 = NC1 as u128;

    // m = l[0..4] + l[4..8] * NC (385 bits: m0..m6)
    let mut c: u128 = l[0] as u128 + n0 * nc0;
    let m0 = c as u64;
    c >>= 64;

    c += l[1] as u128 + n0 * nc1 + n1 * nc0;
    let m1 = c as u64;
    c >>= 64;

    c += l[2] as u128 + n0 + n1 * nc1 + n2 * nc0;
    let m2 = c as u64;
    c >>= 64;

    c += l[3] as u128 + n1 + n2 * nc1 + n3 * nc0;
    let m3 = c as u64;
    c >>= 64;

    c += n2 + n3 * nc1;
    let m4 = c as u64;
    c >>= 64;

    c += n3;
    let m5 = c as u64;
    let m6 = (c >> 64) as u64;

    // p = m[0..4] + m[4..7] * NC (<= 258 bits: p0..p4)
    let u0 = m4 as u128;
    let u1 = m5 as u128;
    let u2 = m6 as u128;

    let mut d: u128 = m0 as u128 + u0 * nc0;
    let p0 = d as u64;
    d >>= 64;

    d += m1 as u128 + u0 * nc1 + u1 * nc0;
    let p1 = d as u64;
    d >>= 64;

    d += m2 as u128 + u0 + u1 * nc1 + u2 * nc0;
    let p2 = d as u64;
    d >>= 64;

    d += m3 as u128 + u1 + u2 * nc1;
    let p3 = d as u64;
    let p4 = ((d >> 64) + u2) as u64;

    // Final fold: p4 <= 2. Add p4 * NC into p0..p3.
    let mut r = [p0, p1, p2, p3];
    let mut ov = p4 as u128;
    if ov != 0 {
        let mut e: u128 = r[0] as u128 + ov * nc0;
        r[0] = e as u64;
        e >>= 64;
        e += r[1] as u128 + ov * nc1;
        r[1] = e as u64;
        e >>= 64;
        e += r[2] as u128 + ov;
        r[2] = e as u64;
        e >>= 64;
        e += r[3] as u128;
        r[3] = e as u64;
        ov = e >> 64;
    }
    if ov != 0 || ge_u256(r, N) {
        r = sub_u256(r, N).0;
    }
    Scalar(r)
}

/// Compact wNAF representation: bitmask of nonzero positions + packed signed odd digits.
#[derive(Clone, Copy)]
pub struct WnafStream {
    pub m0: u64,
    pub m1: u64,
    pub m2: u64,
    pub count: u8,
    pub digits: [i16; 32],
    pub positions: [u8; 32],
}

/// Fast `ctz`-skipping wNAF recoder for a 129-bit `SignedHalf`.
/// Produces odd signed digits in `[-(2^(w-1)-1), 2^(w-1)-1]` at strictly increasing bit positions.
#[inline]
pub fn wnaf_recode<const W: u32>(half: SignedHalf) -> WnafStream {
    let mut w0 = half.mag[0];
    let mut w1 = half.mag[1];
    let mut w2 = half.mag[2];
    let mask = (1u32 << W) - 1;
    let half_w = 1u32 << (W - 1);
    let full_w = 1u32 << W;
    let mut bit = 0u32;
    let mut out = WnafStream {
        m0: 0,
        m1: 0,
        m2: 0,
        count: 0,
        digits: [0; 32],
        positions: [0; 32],
    };

    loop {
        if w0 == 0 {
            if w1 == 0 {
                if w2 == 0 {
                    break;
                }
                w0 = w2;
                w2 = 0;
                bit += 128;
            } else {
                w0 = w1;
                w1 = w2;
                w2 = 0;
                bit += 64;
            }
        }
        let tz = w0.trailing_zeros();
        if tz != 0 {
            let rsh = 64 - tz;
            w0 = (w0 >> tz) | (w1 << rsh);
            w1 = (w1 >> tz) | (w2 << rsh);
            w2 >>= tz;
            bit += tz;
        }
        let word = (w0 as u32) & mask;
        let digit: i16;
        if word >= half_w {
            let mag = (full_w - word) as i16;
            digit = if half.neg { mag } else { -mag };
            // Add `full_w - word` -> shifts out W bits and adds 1 at bit W!
            let (nw0, c0) = (w0 >> W).overflowing_add((w1 << (64 - W)) | 1);
            // Wait: careful! `(w0 >> W) | (w1 << (64 - W))` then + 1!
            let shifted0 = (w0 >> W) | (w1 << (64 - W));
            let shifted1 = (w1 >> W) | (w2 << (64 - W));
            let shifted2 = w2 >> W;
            let _ = (nw0, c0);
            let (s0, c0) = shifted0.overflowing_add(1);
            let (s1, c1) = shifted1.overflowing_add(c0 as u64);
            let s2 = shifted2.wrapping_add(c1 as u64);
            w0 = s0;
            w1 = s1;
            w2 = s2;
        } else {
            let mag = word as i16;
            digit = if half.neg { -mag } else { mag };
            w0 = (w0 >> W) | (w1 << (64 - W));
            w1 = (w1 >> W) | (w2 << (64 - W));
            w2 >>= W;
        }
        let idx = out.count as usize;
        out.digits[idx] = digit;
        out.positions[idx] = bit as u8;
        if bit < 64 {
            out.m0 |= 1u64 << bit;
        } else if bit < 128 {
            out.m1 |= 1u64 << (bit - 64);
        } else {
            out.m2 |= 1u64 << (bit - 128);
        }
        out.count += 1;
        bit += W;
    }

    out
}
