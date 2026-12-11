//! NIST P-256 (`secp256r1`) field arithmetic modulo `p = 2^256 - 2^224 + 2^192 + 2^96 - 1`
//! in 4x64-bit Montgomery form (`R = 2^256`), with Gueron-Krasnov BMI2+ADX inline assembly.

#![allow(dead_code)]

use crate::safegcd::{self, ModInfo};

/// P-256 prime `p = 2^256 - 2^224 + 2^192 + 2^96 - 1` (little-endian 4x64).
pub const P: [u64; 4] = [
    0xFFFF_FFFF_FFFF_FFFF,
    0x0000_0000_FFFF_FFFF,
    0x0000_0000_0000_0000,
    0xFFFF_FFFF_0000_0001,
];

/// `R = 2^256 mod p`.
pub const R_MOD_P: [u64; 4] = [
    0x0000_0000_0000_0001,
    0xFFFF_FFFF_0000_0000,
    0xFFFF_FFFF_FFFF_FFFF,
    0x0000_0000_FFFF_FFFE,
];

/// `R^2 = 2^512 mod p`.
pub const R2_MOD_P: [u64; 4] = [
    0x0000_0000_0000_0003,
    0xFFFF_FFFB_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFE,
    0x0000_0004_FFFF_FFFD,
];

/// Curve constant `b * R mod p`.
pub const B_MONT: [u64; 4] = [
    0xD89C_DF62_29C4_BDDF,
    0xACF0_05CD_7884_3090,
    0xE5A2_20AB_F721_2ED6,
    0xDC30_061D_0487_4834,
];

const MODINFO_P: ModInfo = ModInfo::new(P);

/// Field element in `[0, p)` stored in Montgomery form (`a * 2^256 mod p`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Fe(pub [u64; 4]);

#[inline(always)]
fn sub_p_if_ge(a: [u64; 4], carry: bool) -> [u64; 4] {
    let (d0, b0) = a[0].overflowing_sub(P[0]);
    let (d1, b1a) = a[1].overflowing_sub(P[1]);
    let (d1, b1b) = d1.overflowing_sub(b0 as u64);
    let b1 = b1a || b1b;
    let (d2, b2a) = a[2].overflowing_sub(P[2]);
    let (d2, b2b) = d2.overflowing_sub(b1 as u64);
    let b2 = b2a || b2b;
    let (d3, b3a) = a[3].overflowing_sub(P[3]);
    let (d3, b3b) = d3.overflowing_sub(b2 as u64);
    if carry || !(b3a || b3b) {
        [d0, d1, d2, d3]
    } else {
        a
    }
}

/// Portable 4x64 Montgomery multiplication (`a * b * 2^-256 mod p`).
#[inline]
fn fe_mul_portable(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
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
        let q = t[i] as u64 as u128;
        let v1 = t[i + 1] + q + q * (P[1] as u128);
        t[i + 1] = v1 & 0xFFFF_FFFF_FFFF_FFFF;
        let v2 = t[i + 2] + (v1 >> 64);
        t[i + 2] = v2 & 0xFFFF_FFFF_FFFF_FFFF;
        let v3 = t[i + 3] + (v2 >> 64) + q * (P[3] as u128);
        t[i + 3] = v3 & 0xFFFF_FFFF_FFFF_FFFF;
        let mut c = v3 >> 64;
        let mut k = i + 4;
        while c > 0 {
            let vk = t[k] + c;
            t[k] = vk & 0xFFFF_FFFF_FFFF_FFFF;
            c = vk >> 64;
            k += 1;
        }
    }
    sub_p_if_ge([t[4] as u64, t[5] as u64, t[6] as u64, t[7] as u64], t[8] != 0)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fe_add_x86(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let (mut s0, mut s1, mut s2, mut s3) = (a[0], a[1], a[2], a[3]);
    let (d0, d1, d2, d3): (u64, u64, u64, u64);
    core::arch::asm!(
        "add {s0}, {b0}",
        "adc {s1}, {b1}",
        "adc {s2}, {b2}",
        "adc {s3}, {b3}",
        "sbb {c}, {c}",
        "mov {d0}, {s0}",
        "mov {d1}, {s1}",
        "mov {d2}, {s2}",
        "mov {d3}, {s3}",
        "sub {d0}, -1",
        "sbb {d1}, {p1}",
        "sbb {d2}, 0",
        "sbb {d3}, {p3}",
        "sbb {c}, 0",
        "cmovnc {s0}, {d0}",
        "cmovnc {s1}, {d1}",
        "cmovnc {s2}, {d2}",
        "cmovnc {s3}, {d3}",
        s0 = inout(reg) s0,
        s1 = inout(reg) s1,
        s2 = inout(reg) s2,
        s3 = inout(reg) s3,
        b0 = in(reg) b[0],
        b1 = in(reg) b[1],
        b2 = in(reg) b[2],
        b3 = in(reg) b[3],
        p1 = in(reg) P[1],
        p3 = in(reg) P[3],
        c = out(reg) _,
        d0 = out(reg) d0,
        d1 = out(reg) d1,
        d2 = out(reg) d2,
        d3 = out(reg) d3,
        options(pure, nomem, nostack),
    );
    let _ = (d0, d1, d2, d3);
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fe_sub_x86(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let (mut d0, mut d1, mut d2, mut d3) = (a[0], a[1], a[2], a[3]);
    let (s0, s1, s2, s3): (u64, u64, u64, u64);
    core::arch::asm!(
        "sub {d0}, {b0}",
        "sbb {d1}, {b1}",
        "sbb {d2}, {b2}",
        "sbb {d3}, {b3}",
        "sbb {brw}, {brw}",
        "mov {s0}, {d0}",
        "mov {s1}, {d1}",
        "mov {s2}, {d2}",
        "mov {s3}, {d3}",
        "add {s0}, -1",
        "adc {s1}, {p1}",
        "adc {s2}, 0",
        "adc {s3}, {p3}",
        "test {brw}, {brw}",
        "cmovnz {d0}, {s0}",
        "cmovnz {d1}, {s1}",
        "cmovnz {d2}, {s2}",
        "cmovnz {d3}, {s3}",
        d0 = inout(reg) d0,
        d1 = inout(reg) d1,
        d2 = inout(reg) d2,
        d3 = inout(reg) d3,
        b0 = in(reg) b[0],
        b1 = in(reg) b[1],
        b2 = in(reg) b[2],
        b3 = in(reg) b[3],
        p1 = in(reg) P[1],
        p3 = in(reg) P[3],
        brw = out(reg) _,
        s0 = out(reg) s0,
        s1 = out(reg) s1,
        s2 = out(reg) s2,
        s3 = out(reg) s3,
        options(pure, nomem, nostack),
    );
    let _ = (s0, s1, s2, s3);
    [d0, d1, d2, d3]
}

/// Gueron-Krasnov `ecp_nistz256` 4x64 BMI2+ADX Montgomery multiply with fused zero-mul
/// CIOS reduction: interleaves each `a[i] * b` row directly with its 9-instruction P-256
/// Montgomery reduction step so only 5 accumulator limbs live in registers (zero spills!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,adx")]
#[inline]
pub(crate) unsafe fn fe_mul_bmi2_adx(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (mut r0, mut r1, mut r2, mut r3): (u64, u64, u64, u64);
    core::arch::asm!(
        // --- Row 0: a[0] * b[0..4] -> (r0, r1, r2, r3, r4), then Mont-reduce r0 -> (r1, r2, r3, r4, r5) ---
        "mov rdx, [{a}]",
        "mulx {r1}, {r0}, [{b}]",
        "mulx {r2}, rax, [{b} + 8]",
        "add {r1}, rax",
        "mulx {r3}, rax, [{b} + 16]",
        "adc {r2}, rax",
        "mulx {r4}, rax, [{b} + 24]",
        "adc {r3}, rax",
        "adc {r4}, 0",
        "xor {r5}, {r5}",

        // Reduce r0: p3_lo = r0 - (r0<<32), p3_hi = r0 - (r0>>32) - brw
        "mov rax, {r0}",
        "shl rax, 32",
        "mov rcx, {r0}",
        "shr rcx, 32",
        "mov rdx, {r0}",
        "sub rdx, rax",
        "sbb {r0}, rcx",
        "add {r1}, rax",
        "adc {r2}, rcx",
        "adc {r3}, rdx",
        "adc {r4}, {r0}",
        "adc {r5}, 0",

        // --- Row 1: add a[1] * b[0..4] into (r1, r2, r3, r4, r5) -> carry in r0 ---
        "xor {r0}, {r0}",
        "mov rdx, [{a} + 8]",
        "mulx rcx, rax, [{b}]",
        "adcx {r1}, rax",
        "adox {r2}, rcx",
        "mulx rcx, rax, [{b} + 8]",
        "adcx {r2}, rax",
        "adox {r3}, rcx",
        "mulx rcx, rax, [{b} + 16]",
        "adcx {r3}, rax",
        "adox {r4}, rcx",
        "mulx rcx, rax, [{b} + 24]",
        "adcx {r4}, rax",
        "adox {r5}, rcx",
        "adcx {r5}, {r0}",
        "adox {r0}, {r0}",
        "adc {r0}, 0",

        // Reduce r1 into (r2, r3, r4, r5, r0)
        "mov rax, {r1}",
        "shl rax, 32",
        "mov rcx, {r1}",
        "shr rcx, 32",
        "mov rdx, {r1}",
        "sub rdx, rax",
        "sbb {r1}, rcx",
        "add {r2}, rax",
        "adc {r3}, rcx",
        "adc {r4}, rdx",
        "adc {r5}, {r1}",
        "adc {r0}, 0",

        // --- Row 2: add a[2] * b[0..4] into (r2, r3, r4, r5, r0) -> carry in r1 ---
        "xor {r1}, {r1}",
        "mov rdx, [{a} + 16]",
        "mulx rcx, rax, [{b}]",
        "adcx {r2}, rax",
        "adox {r3}, rcx",
        "mulx rcx, rax, [{b} + 8]",
        "adcx {r3}, rax",
        "adox {r4}, rcx",
        "mulx rcx, rax, [{b} + 16]",
        "adcx {r4}, rax",
        "adox {r5}, rcx",
        "mulx rcx, rax, [{b} + 24]",
        "adcx {r5}, rax",
        "adox {r0}, rcx",
        "adcx {r0}, {r1}",
        "adox {r1}, {r1}",
        "adc {r1}, 0",

        // Reduce r2 into (r3, r4, r5, r0, r1)
        "mov rax, {r2}",
        "shl rax, 32",
        "mov rcx, {r2}",
        "shr rcx, 32",
        "mov rdx, {r2}",
        "sub rdx, rax",
        "sbb {r2}, rcx",
        "add {r3}, rax",
        "adc {r4}, rcx",
        "adc {r5}, rdx",
        "adc {r0}, {r2}",
        "adc {r1}, 0",

        // --- Row 3: add a[3] * b[0..4] into (r3, r4, r5, r0, r1) -> carry in r2 ---
        "xor {r2}, {r2}",
        "mov rdx, [{a} + 24]",
        "mulx rcx, rax, [{b}]",
        "adcx {r3}, rax",
        "adox {r4}, rcx",
        "mulx rcx, rax, [{b} + 8]",
        "adcx {r4}, rax",
        "adox {r5}, rcx",
        "mulx rcx, rax, [{b} + 16]",
        "adcx {r5}, rax",
        "adox {r0}, rcx",
        "mulx rcx, rax, [{b} + 24]",
        "adcx {r0}, rax",
        "adox {r1}, rcx",
        "adcx {r1}, {r2}",
        "adox {r2}, {r2}",
        "adc {r2}, 0",

        // Reduce r3 into (r4, r5, r0, r1, r2) -> final 4 limbs in (r4, r5, r0, r1), top carry in r2
        "mov rax, {r3}",
        "shl rax, 32",
        "mov rcx, {r3}",
        "shr rcx, 32",
        "mov rdx, {r3}",
        "sub rdx, rax",
        "sbb {r3}, rcx",
        "add {r4}, rax",
        "adc {r5}, rcx",
        "adc {r0}, rdx",
        "adc {r1}, {r3}",
        "adc {r2}, 0",

        // Conditional subtract P: try (r4, r5, r0, r1) - P into (rax, rcx, rdx, r3)
        "mov rax, {r4}",
        "mov rcx, {r5}",
        "mov rdx, {r0}",
        "mov {r3}, {r1}",
        "sub rax, -1",
        "sbb rcx, {p1}",
        "sbb rdx, 0",
        "sbb {r3}, {p3}",
        "sbb {r2}, 0",
        "cmovnc {r4}, rax",
        "cmovnc {r5}, rcx",
        "cmovnc {r0}, rdx",
        "cmovnc {r1}, {r3}",

        // Move result into (r0, r1, r2, r3) = (r4, r5, r0, r1)
        "mov {r2}, {r0}",
        "mov {r3}, {r1}",
        "mov {r0}, {r4}",
        "mov {r1}, {r5}",

        a = in(reg) a.as_ptr(),
        b = in(reg) b.as_ptr(),
        p1 = in(reg) P[1],
        p3 = in(reg) P[3],
        r0 = out(reg) r0,
        r1 = out(reg) r1,
        r2 = out(reg) r2,
        r3 = out(reg) r3,
        r4 = out(reg) _,
        r5 = out(reg) _,
        out("rax") _,
        out("rcx") _,
        out("rdx") _,
        options(pure, readonly, nostack),
    );
    [r0, r1, r2, r3]
}

/// Dedicated 10-`mulx` squaring + 4-step zero-mul Gueron-Krasnov Montgomery reduction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,adx")]
#[inline]
pub(crate) unsafe fn fe_sqr_bmi2_adx(a: &[u64; 4]) -> [u64; 4] {
    let (mut r0, mut r1, mut r2, mut r3): (u64, u64, u64, u64);
    core::arch::asm!(
        // Off-diagonal 6 products: a0*a1, a0*a2, a0*a3, a1*a2, a1*a3, a2*a3 -> (r1..r6)
        "mov rdx, [{a}]",
        "mulx {r2}, {r1}, [{a} + 8]",
        "mulx {r3}, rax, [{a} + 16]",
        "add {r2}, rax",
        "mulx {r4}, rax, [{a} + 24]",
        "adc {r3}, rax",
        "adc {r4}, 0",

        "xor {r5}, {r5}",
        "mov rdx, [{a} + 8]",
        "mulx rcx, rax, [{a} + 16]",
        "adcx {r3}, rax",
        "adox {r4}, rcx",
        "mulx rcx, rax, [{a} + 24]",
        "adcx {r4}, rax",
        "adox {r5}, rcx",
        "adcx {r5}, {z}",
        "adox {r5}, {z}",

        "mov rdx, [{a} + 16]",
        "mulx {r6}, rax, [{a} + 24]",
        "add {r5}, rax",
        "adc {r6}, 0",

        // Double off-diagonal terms (r1..r6) -> (r1..r7)
        "xor {r7}, {r7}",
        "add {r1}, {r1}",
        "adc {r2}, {r2}",
        "adc {r3}, {r3}",
        "adc {r4}, {r4}",
        "adc {r5}, {r5}",
        "adc {r6}, {r6}",
        "adc {r7}, 0",

        // Add 4 diagonal squares a0^2, a1^2, a2^2, a3^2 -> (r0..r7)
        "mov rdx, [{a}]",
        "mulx rcx, {r0}, rdx",
        "add {r1}, rcx",
        "mov rdx, [{a} + 8]",
        "mulx rcx, rax, rdx",
        "adc {r2}, rax",
        "adc {r3}, rcx",
        "mov rdx, [{a} + 16]",
        "mulx rcx, rax, rdx",
        "adc {r4}, rax",
        "adc {r5}, rcx",
        "mov rdx, [{a} + 24]",
        "mulx rcx, rax, rdx",
        "adc {r6}, rax",
        "adc {r7}, rcx",

        // 4-step Gueron-Krasnov zero-mul Montgomery reduction on (r0..r7) -> (r4..r7) + carry in r0
        "mov rax, {r0}",
        "shl rax, 32",
        "mov rcx, {r0}",
        "shr rcx, 32",
        "mov rdx, {r0}",
        "sub rdx, rax",
        "sbb {r0}, rcx",
        "add {r1}, rax",
        "adc {r2}, rcx",
        "adc {r3}, rdx",
        "adc {r4}, {r0}",
        "adc {r5}, 0",
        "adc {r6}, 0",
        "adc {r7}, 0",
        "sbb {r0}, {r0}",
        "neg {r0}",

        "mov rax, {r1}",
        "shl rax, 32",
        "mov rcx, {r1}",
        "shr rcx, 32",
        "mov rdx, {r1}",
        "sub rdx, rax",
        "sbb {r1}, rcx",
        "add {r2}, rax",
        "adc {r3}, rcx",
        "adc {r4}, rdx",
        "adc {r5}, {r1}",
        "adc {r6}, 0",
        "adc {r7}, 0",
        "adc {r0}, 0",

        "mov rax, {r2}",
        "shl rax, 32",
        "mov rcx, {r2}",
        "shr rcx, 32",
        "mov rdx, {r2}",
        "sub rdx, rax",
        "sbb {r2}, rcx",
        "add {r3}, rax",
        "adc {r4}, rcx",
        "adc {r5}, rdx",
        "adc {r6}, {r2}",
        "adc {r7}, 0",
        "adc {r0}, 0",

        "mov rax, {r3}",
        "shl rax, 32",
        "mov rcx, {r3}",
        "shr rcx, 32",
        "mov rdx, {r3}",
        "sub rdx, rax",
        "sbb {r3}, rcx",
        "add {r4}, rax",
        "adc {r5}, rcx",
        "adc {r6}, rdx",
        "adc {r7}, {r3}",
        "adc {r0}, 0",

        "mov rax, {r4}",
        "mov rcx, {r5}",
        "mov rdx, {r6}",
        "mov {r1}, {r7}",
        "sub rax, -1",
        "sbb rcx, {p1}",
        "sbb rdx, 0",
        "sbb {r1}, {p3}",
        "sbb {r0}, 0",
        "cmovnc {r4}, rax",
        "cmovnc {r5}, rcx",
        "cmovnc {r6}, rdx",
        "cmovnc {r7}, {r1}",

        "mov {r0}, {r4}",
        "mov {r1}, {r5}",
        "mov {r2}, {r6}",
        "mov {r3}, {r7}",

        a = in(reg) a.as_ptr(),
        z = in(reg) 0u64,
        p1 = in(reg) P[1],
        p3 = in(reg) P[3],
        r0 = out(reg) r0,
        r1 = out(reg) r1,
        r2 = out(reg) r2,
        r3 = out(reg) r3,
        r4 = out(reg) _,
        r5 = out(reg) _,
        r6 = out(reg) _,
        r7 = out(reg) _,
        out("rax") _,
        out("rcx") _,
        out("rdx") _,
        options(pure, readonly, nostack),
    );
    [r0, r1, r2, r3]
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_bmi2_adx() -> bool {
    #[cfg(all(target_feature = "bmi2", target_feature = "adx"))]
    {
        true
    }
    #[cfg(not(all(target_feature = "bmi2", target_feature = "adx")))]
    {
        std::arch::is_x86_feature_detected!("bmi2") && std::arch::is_x86_feature_detected!("adx")
    }
}

impl Fe {
    pub const ZERO: Self = Self([0; 4]);
    pub const ONE: Self = Self(R_MOD_P);
    pub const B: Self = Self(B_MONT);

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline]
    pub fn from_be_bytes(bytes: &[u8; 32]) -> Option<Self> {
        let w3 = u64::from_be_bytes(bytes[0..8].try_into().unwrap());
        let w2 = u64::from_be_bytes(bytes[8..16].try_into().unwrap());
        let w1 = u64::from_be_bytes(bytes[16..24].try_into().unwrap());
        let w0 = u64::from_be_bytes(bytes[24..32].try_into().unwrap());
        let (_, b0) = w0.overflowing_sub(P[0]);
        let (d1, b1a) = w1.overflowing_sub(P[1]);
        let (_, b1b) = d1.overflowing_sub(b0 as u64);
        let b1 = b1a || b1b;
        let (d2, b2a) = w2.overflowing_sub(P[2]);
        let (_, b2b) = d2.overflowing_sub(b1 as u64);
        let b2 = b2a || b2b;
        let (d3, b3a) = w3.overflowing_sub(P[3]);
        let (_, b3b) = d3.overflowing_sub(b2 as u64);
        if !(b3a || b3b) {
            return None;
        }
        Some(Self([w0, w1, w2, w3]).mul(Self(R2_MOD_P)))
    }

    #[inline(always)]
    pub fn to_mont(raw: [u64; 4]) -> Self {
        Self(raw).mul(Self(R2_MOD_P))
    }

    #[inline(always)]
    pub fn from_mont(self) -> [u64; 4] {
        self.mul(Self([1, 0, 0, 0])).0
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            return Self(unsafe { fe_add_x86(self.0, rhs.0) });
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let (s0, c0) = self.0[0].overflowing_add(rhs.0[0]);
            let (s1, c1a) = self.0[1].overflowing_add(rhs.0[1]);
            let (s1, c1b) = s1.overflowing_add(c0 as u64);
            let c1 = c1a || c1b;
            let (s2, c2a) = self.0[2].overflowing_add(rhs.0[2]);
            let (s2, c2b) = s2.overflowing_add(c1 as u64);
            let c2 = c2a || c2b;
            let (s3, c3a) = self.0[3].overflowing_add(rhs.0[3]);
            let (s3, c3b) = s3.overflowing_add(c2 as u64);
            Self(sub_p_if_ge([s0, s1, s2, s3], c3a || c3b))
        }
    }

    #[inline(always)]
    pub fn double(self) -> Self {
        self.add(self)
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            return Self(unsafe { fe_sub_x86(self.0, rhs.0) });
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let (d0, b0) = self.0[0].overflowing_sub(rhs.0[0]);
            let (d1, b1a) = self.0[1].overflowing_sub(rhs.0[1]);
            let (d1, b1b) = d1.overflowing_sub(b0 as u64);
            let b1 = b1a || b1b;
            let (d2, b2a) = self.0[2].overflowing_sub(rhs.0[2]);
            let (d2, b2b) = d2.overflowing_sub(b1 as u64);
            let b2 = b2a || b2b;
            let (d3, b3a) = self.0[3].overflowing_sub(rhs.0[3]);
            let (d3, b3b) = d3.overflowing_sub(b2 as u64);
            if b3a || b3b {
                let (s0, c0) = d0.overflowing_add(P[0]);
                let (s1, c1a) = d1.overflowing_add(P[1]);
                let (s1, c1b) = s1.overflowing_add(c0 as u64);
                let c1 = c1a || c1b;
                let (s2, c2a) = d2.overflowing_add(P[2]);
                let (s2, c2b) = s2.overflowing_add(c1 as u64);
                let c2 = c2a || c2b;
                let s3 = d3.wrapping_add(P[3]).wrapping_add(c2 as u64);
                Self([s0, s1, s2, s3])
            } else {
                Self([d0, d1, d2, d3])
            }
        }
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        if self.is_zero() {
            self
        } else {
            Self(P).sub(self)
        }
    }

    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if has_bmi2_adx() {
                return Self(unsafe { fe_mul_bmi2_adx(&self.0, &rhs.0) });
            }
        }
        Self(fe_mul_portable(self.0, rhs.0))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi2,adx")]
    #[inline]
    pub(crate) unsafe fn mul_bmi2(self, rhs: Self) -> Self {
        Self(fe_mul_bmi2_adx(&self.0, &rhs.0))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi2,adx")]
    #[inline]
    pub(crate) unsafe fn sqr_bmi2(self) -> Self {
        Self(fe_sqr_bmi2_adx(&self.0))
    }

    #[inline(always)]
    pub fn sqr(self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if has_bmi2_adx() {
                return Self(unsafe { fe_sqr_bmi2_adx(&self.0) });
            }
        }
        self.mul(self)
    }

    #[inline]
    pub fn invert(self) -> Self {
        let inv_raw = safegcd::invert_var(self.from_mont(), &MODINFO_P);
        Self::to_mont(inv_raw)
    }
}

#[inline]
pub(crate) fn invert_raw_mod_p(x: [u64; 4]) -> [u64; 4] {
    safegcd::invert_var(x, &MODINFO_P)
}
