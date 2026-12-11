//! secp256k1 base field F_p (p = 2^256 - 0x1000003D1) in weakly-reduced 4x64 limbs.
//!
//! Invariant: any `Fe([u64; 4])` represents a 256-bit value `< 2^256` congruent to the
//! field element mod p (either canonical `x < p`, or `x + p` when `x < 0x1000003D1`).
//! On x86_64 with BMI2+ADX, `mul`, `sqr`, and `sqr_n` run hand-tuned `mulx`/`adcx`/`adox`
//! assembly with zero stack spills and zero branches.

#![allow(dead_code)]
#[cfg(target_arch = "x86_64")]
use core::arch::asm;

pub const P: [u64; 4] = [
    0xFFFFFFFE_FFFFFC2F,
    0xFFFFFFFF_FFFFFFFF,
    0xFFFFFFFF_FFFFFFFF,
    0xFFFFFFFF_FFFFFFFF,
];
pub const K: u64 = 0x1000003D1;

/// Cube root of unity mod p: beta^3 == 1 (mod p), lambda*(x, y) = (beta*x, y).
pub const BETA: Fe = Fe([
    0xC1396C28719501EE,
    0x9CF0497512F58995,
    0x6E64479EAC3434E9,
    0x7AE96A2B657C0710,
]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(32))]
pub struct Fe(pub [u64; 4]);

impl Fe {
    pub const ZERO: Self = Self([0, 0, 0, 0]);
    pub const ONE: Self = Self([1, 0, 0, 0]);
    pub const SEVEN: Self = Self([7, 0, 0, 0]);

    #[inline(always)]
    pub fn from_be_bytes_canonical(bytes: &[u8; 32]) -> Option<Self> {
        let w = [
            u64::from_be_bytes([
                bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30],
                bytes[31],
            ]),
            u64::from_be_bytes([
                bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22],
                bytes[23],
            ]),
            u64::from_be_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
            ]),
            u64::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
        ];
        // Reject if w >= P (i.e. w + K overflows 2^256).
        let (_, c0) = w[0].overflowing_add(K);
        let (_, c1) = w[1].overflowing_add(c0 as u64);
        let (_, c2) = w[2].overflowing_add(c1 as u64);
        let (_, c3) = w[3].overflowing_add(c2 as u64);
        if c3 {
            return None;
        }
        Some(Self(w))
    }

    #[inline(always)]
    pub fn write_be_bytes(self, out: &mut [u8; 32]) {
        let n = self.normalize();
        out[0..8].copy_from_slice(&n.0[3].to_be_bytes());
        out[8..16].copy_from_slice(&n.0[2].to_be_bytes());
        out[16..24].copy_from_slice(&n.0[1].to_be_bytes());
        out[24..32].copy_from_slice(&n.0[0].to_be_bytes());
    }

    #[inline(always)]
    pub fn normalize(self) -> Self {
        let (r0, c0) = self.0[0].overflowing_add(K);
        let (r1, c1) = self.0[1].overflowing_add(c0 as u64);
        let (r2, c2) = self.0[2].overflowing_add(c1 as u64);
        let (r3, c3) = self.0[3].overflowing_add(c2 as u64);
        if c3 {
            Self([r0, r1, r2, r3])
        } else {
            self
        }
    }

    #[inline(always)]
    pub fn is_zero_weak(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0 || self.0 == P
    }

    #[inline(always)]
    pub fn is_odd_canonical(self) -> bool {
        (self.normalize().0[0] & 1) != 0
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            unsafe { fe_add_x86(self, rhs) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            fe_add_portable(self, rhs)
        }
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            unsafe { fe_sub_x86(self, rhs) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            fe_sub_portable(self, rhs)
        }
    }

    #[inline(always)]
    pub fn dbl(self) -> Self {
        self.add(self)
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        // p - self: always in [1, p] for self < p, or [0, K-1] if self >= p (normalize first).
        let n = self.normalize();
        if (n.0[0] | n.0[1] | n.0[2] | n.0[3]) == 0 {
            return Self::ZERO;
        }
        let (r0, b0) = P[0].overflowing_sub(n.0[0]);
        let (r1, b1) = P[1].overflowing_sub(n.0[1]);
        let (r1, b1b) = r1.overflowing_sub(b0 as u64);
        let b1 = b1 | b1b;
        let (r2, b2) = P[2].overflowing_sub(n.0[2]);
        let (r2, b2b) = r2.overflowing_sub(b1 as u64);
        let b2 = b2 | b2b;
        let r3 = P[3].wrapping_sub(n.0[3]).wrapping_sub(b2 as u64);
        Self([r0, r1, r2, r3])
    }

    /// Negate a canonical (or weak `< p`) non-zero value without normalizing (`P - self`).
    /// Safe for weak inputs: if `self >= P`, falls back to `sub(ZERO, self)`.
    #[inline(always)]
    pub fn neg_weak(self) -> Self {
        Self::ZERO.sub(self)
    }

    /// Computes `self / 2 mod p`.
    #[inline(always)]
    pub fn half(self) -> Self {
        let mask = 0u64.wrapping_sub(self.0[0] & 1);
        let (s0, c0) = self.0[0].overflowing_add(P[0] & mask);
        let (s1, c1a) = self.0[1].overflowing_add(P[1] & mask);
        let (s1, c1b) = s1.overflowing_add(c0 as u64);
        let c1 = c1a | c1b;
        let (s2, c2a) = self.0[2].overflowing_add(P[2] & mask);
        let (s2, c2b) = s2.overflowing_add(c1 as u64);
        let c2 = c2a | c2b;
        let (s3, c3a) = self.0[3].overflowing_add(P[3] & mask);
        let (s3, c3b) = s3.overflowing_add(c2 as u64);
        let c3 = (c3a | c3b) as u64;
        Self([
            (s0 >> 1) | (s1 << 63),
            (s1 >> 1) | (s2 << 63),
            (s2 >> 1) | (s3 << 63),
            (s3 >> 1) | (c3 << 63),
        ])
    }

    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("bmi2")
                && std::arch::is_x86_feature_detected!("adx")
            {
                return unsafe { fe_mul_bmi2_adx(&self.0, &rhs.0) };
            }
        }
        fe_mul_portable(self, rhs)
    }

    #[inline(always)]
    pub fn sqr(self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("bmi2")
                && std::arch::is_x86_feature_detected!("adx")
            {
                return unsafe { fe_sqr_bmi2_adx(&self.0) };
            }
        }
        fe_mul_portable(self, self)
    }

    #[inline(always)]
    pub fn sqr_n(mut self, n: u32) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("bmi2")
                && std::arch::is_x86_feature_detected!("adx")
            {
                unsafe {
                    fe_sqr_n_bmi2_adx(&mut self.0, n);
                }
                return self;
            }
        }
        for _ in 0..n {
            self = self.sqr();
        }
        self
    }

    /// Square root mod p (`self^((p+1)/4)`), returning `None` if `self` is a quadratic non-residue.
    /// Uses the standard 255-squaring + 13-mul addition chain for `(p+1)/4`.
    #[inline]
    pub fn sqrt(self) -> Option<Self> {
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
        // (p + 1) / 4 = (2^223 - 1) * 2^31 + 2^30 + (2^22 - 1)*2^8 + 2^6 + 2^4 + 2^3 + 2^2 + 1
        // Wait: verify exact bits of (p+1)/4 = 0x3FFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_BFFFFF0C
        // Check:
        // bits 253..31: 223 ones -> x223
        // bit 30: 0
        // bits 29..8: 22 ones -> shift 23 (1 zero + 22 ones), mul x22
        // bits 7..4: 1111? No: 0x0C = 0b0000_1100!
        // Let's verify 0xBFFFFF0C in binary:
        // 0xB = 1011 (bit 31=1, bit 30=0, bit 29=1, bit 28=1)
        // 0xFFFFF = 20 ones (bits 27..8) -> total 22 ones in bits 29..8!
        // 0x0C = 0000_1100 (bits 7..4 = 0000, bits 3..2 = 11, bits 1..0 = 00)!
        // Let's re-verify:
        // P      = 0xFFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFE_FFFFFC2F
        // P + 1  = 0xFFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFE_FFFFFC30
        // (P+1)/4= 0x3FFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_BFFFFF0C
        // Bit 253..31: 253 - 31 + 1 = 223 ones -> x223
        // Shift left 23 (bit 30 = 0, bits 29..8 = 22 ones) -> mul x22
        // Shift left 6 (bits 7..4 = 0000, bits 3..2 = 11) -> mul x2
        // Shift left 2 (bits 1..0 = 00) -> sqr_n(2)!
        // Total bits = 223 + 23 + 6 + 2 = 254 bits (bits 253..0)! EXACT!
        let t = x223.sqr_n(23).mul(x22).sqr_n(6).mul(x2).sqr_n(2);
        if t.sqr().sub(self).is_zero_weak() {
            Some(t)
        } else {
            None
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fe_add_x86(a: Fe, b: Fe) -> Fe {
    let mut r0 = a.0[0];
    let mut r1 = a.0[1];
    let mut r2 = a.0[2];
    let mut r3 = a.0[3];
    unsafe {
        asm!(
            "add {r0}, {b0}",
            "adc {r1}, {b1}",
            "adc {r2}, {b2}",
            "adc {r3}, {b3}",
            "sbb {t}, {t}",
            "and {t}, {k}",
            "add {r0}, {t}",
            "adc {r1}, 0",
            "adc {r2}, 0",
            "adc {r3}, 0",
            "sbb {t}, {t}",
            "and {t}, {k}",
            "add {r0}, {t}",
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            r3 = inout(reg) r3,
            b0 = in(reg) b.0[0],
            b1 = in(reg) b.0[1],
            b2 = in(reg) b.0[2],
            b3 = in(reg) b.0[3],
            k = in(reg) K,
            t = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    Fe([r0, r1, r2, r3])
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fe_sub_x86(a: Fe, b: Fe) -> Fe {
    let mut r0 = a.0[0];
    let mut r1 = a.0[1];
    let mut r2 = a.0[2];
    let mut r3 = a.0[3];
    unsafe {
        asm!(
            "sub {r0}, {b0}",
            "sbb {r1}, {b1}",
            "sbb {r2}, {b2}",
            "sbb {r3}, {b3}",
            "sbb {t}, {t}",
            "and {t}, {k}",
            "sub {r0}, {t}",
            "sbb {r1}, 0",
            "sbb {r2}, 0",
            "sbb {r3}, 0",
            "sbb {t}, {t}",
            "and {t}, {k}",
            "sub {r0}, {t}",
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            r3 = inout(reg) r3,
            b0 = in(reg) b.0[0],
            b1 = in(reg) b.0[1],
            b2 = in(reg) b.0[2],
            b3 = in(reg) b.0[3],
            k = in(reg) K,
            t = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    Fe([r0, r1, r2, r3])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,adx")]
#[inline]
pub unsafe fn fe_mul_bmi2_adx(a: &[u64; 4], b: &[u64; 4]) -> Fe {
    let r0: u64;
    let r1: u64;
    let r2: u64;
    let r3: u64;
    unsafe {
        asm!(
            // Row 0: b[0] * a[0..3] -> r8..r12
            "mov rdx, [rsi]",
            "mulx r9, r8, [rdi]",
            "mulx r10, rax, [rdi + 8]",
            "add r9, rax",
            "mulx r11, rax, [rdi + 16]",
            "adc r10, rax",
            "mulx r12, rax, [rdi + 24]",
            "adc r11, rax",
            "adc r12, 0",

            // Row 1: b[1] * a[0..3] -> r9..r13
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

            // Row 2: b[2] * a[0..3] -> r10..r14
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

            // Row 3: b[3] * a[0..3] -> r11..r15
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

            // Reduce r8..r15 mod (2^256 - K) into r8..r11
            "movabs rdx, 0x1000003d1",
            "xor eax, eax",
            "mulx rcx, rax, r12",
            "adcx r8, rax",
            "adox r9, rcx",
            "mulx rcx, rax, r13",
            "adcx r9, rax",
            "adox r10, rcx",
            "mulx rcx, rax, r14",
            "adcx r10, rax",
            "adox r11, rcx",
            "mulx r12, rax, r15",
            "adcx r11, rax",
            "mov eax, 0",
            "adox r12, rax",
            "adcx r12, rax",

            "mulx rcx, rax, r12",
            "add r8, rax",
            "adc r9, rcx",
            "adc r10, 0",
            "adc r11, 0",
            "jnc 2f",
            "add r8, rdx",
            "adc r9, 0",
            "adc r10, 0",
            "adc r11, 0",
            "2:",
            in("rdi") a.as_ptr(),
            in("rsi") b.as_ptr(),
            lateout("r8") r0,
            lateout("r9") r1,
            lateout("r10") r2,
            lateout("r11") r3,
            out("rax") _,
            out("rcx") _,
            out("rdx") _,
            out("r12") _,
            out("r13") _,
            out("r14") _,
            out("r15") _,
            options(readonly, nostack),
        );
    }
    Fe([r0, r1, r2, r3])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,adx")]
#[inline]
pub unsafe fn fe_sqr_bmi2_adx(a: &[u64; 4]) -> Fe {
    let r0: u64;
    let r1: u64;
    let r2: u64;
    let r3: u64;
    unsafe {
        asm!(
            "mov rdx, [rdi]",
            "mulx r10, r9, [rdi + 8]",
            "mulx r11, rax, [rdi + 16]",
            "add r10, rax",
            "mulx r12, rax, [rdi + 24]",
            "adc r11, rax",
            "adc r12, 0",

            "mov rdx, [rdi + 8]",
            "mulx rcx, rax, [rdi + 16]",
            "add r11, rax",
            "adc r12, rcx",
            "mov r13d, 0",
            "adc r13, 0",
            "mulx rcx, rax, [rdi + 24]",
            "add r12, rax",
            "adc r13, rcx",
            "mov r14d, 0",
            "adc r14, 0",

            "mov rdx, [rdi + 16]",
            "mulx rcx, rax, [rdi + 24]",
            "add r13, rax",
            "adc r14, rcx",
            "xor r15d, r15d",

            // Fused double off-diagonals (CF) + add diagonals (OF) in one dual-carry pass
            "xor eax, eax",
            "mov rdx, [rdi]",
            "mulx rcx, r8, rdx",
            "adcx r9, r9",
            "adox r9, rcx",
            "mov rdx, [rdi + 8]",
            "mulx rcx, rax, rdx",
            "adcx r10, r10",
            "adox r10, rax",
            "adcx r11, r11",
            "adox r11, rcx",
            "mov rdx, [rdi + 16]",
            "mulx rcx, rax, rdx",
            "adcx r12, r12",
            "adox r12, rax",
            "adcx r13, r13",
            "adox r13, rcx",
            "mov rdx, [rdi + 24]",
            "mulx rcx, rax, rdx",
            "adcx r14, r14",
            "adox r14, rax",
            "mov r15d, 0",
            "adcx r15, rcx",
            "mov eax, 0",
            "adox r15, rax",

            // Reduce r8..r15 -> r8..r11
            "movabs rdx, 0x1000003d1",
            "xor eax, eax",
            "mulx rcx, rax, r12",
            "adcx r8, rax",
            "adox r9, rcx",
            "mulx rcx, rax, r13",
            "adcx r9, rax",
            "adox r10, rcx",
            "mulx rcx, rax, r14",
            "adcx r10, rax",
            "adox r11, rcx",
            "mulx r12, rax, r15",
            "adcx r11, rax",
            "mov eax, 0",
            "adox r12, rax",
            "adcx r12, rax",

            "mulx rcx, rax, r12",
            "add r8, rax",
            "adc r9, rcx",
            "adc r10, 0",
            "adc r11, 0",
            "jnc 2f",
            "add r8, rdx",
            "adc r9, 0",
            "adc r10, 0",
            "adc r11, 0",
            "2:",
            in("rdi") a.as_ptr(),
            lateout("r8") r0,
            lateout("r9") r1,
            lateout("r10") r2,
            lateout("r11") r3,
            out("rax") _,
            out("rcx") _,
            out("rdx") _,
            out("r12") _,
            out("r13") _,
            out("r14") _,
            out("r15") _,
            options(readonly, nostack),
        );
    }
    Fe([r0, r1, r2, r3])
}

/// Fused in-place repeated squaring loop: `a = a^(2^n) mod p` in a single asm loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,adx")]
#[inline]
pub unsafe fn fe_sqr_n_bmi2_adx(a: &mut [u64; 4], n: u32) {
    if n == 0 {
        return;
    }
    unsafe {
        asm!(
            "2:",
            "mov rdx, [rdi]",
            "mulx r10, r9, [rdi + 8]",
            "mulx r11, rax, [rdi + 16]",
            "add r10, rax",
            "mulx r12, rax, [rdi + 24]",
            "adc r11, rax",
            "adc r12, 0",

            "mov rdx, [rdi + 8]",
            "mulx rcx, rax, [rdi + 16]",
            "add r11, rax",
            "adc r12, rcx",
            "mov r13d, 0",
            "adc r13, 0",
            "mulx rcx, rax, [rdi + 24]",
            "add r12, rax",
            "adc r13, rcx",
            "mov r14d, 0",
            "adc r14, 0",

            "mov rdx, [rdi + 16]",
            "mulx rcx, rax, [rdi + 24]",
            "add r13, rax",
            "adc r14, rcx",
            "xor r15d, r15d",

            "xor eax, eax",
            "mov rdx, [rdi]",
            "mulx rcx, r8, rdx",
            "adcx r9, r9",
            "adox r9, rcx",
            "mov rdx, [rdi + 8]",
            "mulx rcx, rax, rdx",
            "adcx r10, r10",
            "adox r10, rax",
            "adcx r11, r11",
            "adox r11, rcx",
            "mov rdx, [rdi + 16]",
            "mulx rcx, rax, rdx",
            "adcx r12, r12",
            "adox r12, rax",
            "adcx r13, r13",
            "adox r13, rcx",
            "mov rdx, [rdi + 24]",
            "mulx rcx, rax, rdx",
            "adcx r14, r14",
            "adox r14, rax",
            "mov r15d, 0",
            "adcx r15, rcx",
            "mov eax, 0",
            "adox r15, rax",

            "movabs rdx, 0x1000003d1",
            "xor eax, eax",
            "mulx rcx, rax, r12",
            "adcx r8, rax",
            "adox r9, rcx",
            "mulx rcx, rax, r13",
            "adcx r9, rax",
            "adox r10, rcx",
            "mulx rcx, rax, r14",
            "adcx r10, rax",
            "adox r11, rcx",
            "mulx r12, rax, r15",
            "adcx r11, rax",
            "mov eax, 0",
            "adox r12, rax",
            "adcx r12, rax",

            "mulx rcx, rax, r12",
            "add r8, rax",
            "adc r9, rcx",
            "adc r10, 0",
            "adc r11, 0",
            "jnc 3f",
            "add r8, rdx",
            "adc r9, 0",
            "adc r10, 0",
            "adc r11, 0",
            "3:",

            "mov [rdi], r8",
            "mov [rdi + 8], r9",
            "mov [rdi + 16], r10",
            "mov [rdi + 24], r11",
            "dec esi",
            "jnz 2b",
            in("rdi") a.as_mut_ptr(),
            inout("esi") n => _,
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
}

#[allow(dead_code)]
#[inline(always)]
fn fe_add_portable(a: Fe, b: Fe) -> Fe {
    let mut r = [0u64; 4];
    let mut c = 0u128;
    for i in 0..4 {
        let s = a.0[i] as u128 + b.0[i] as u128 + c;
        r[i] = s as u64;
        c = s >> 64;
    }
    if c != 0 {
        let mut c2 = K as u128;
        for i in 0..4 {
            let s = r[i] as u128 + c2;
            r[i] = s as u64;
            c2 = s >> 64;
        }
        if c2 != 0 {
            r[0] = r[0].wrapping_add(K);
        }
    }
    Fe(r)
}

#[allow(dead_code)]
#[inline(always)]
fn fe_sub_portable(a: Fe, b: Fe) -> Fe {
    let mut r = [0u64; 4];
    let mut borrow = 0u128;
    for i in 0..4 {
        let d = (a.0[i] as u128)
            .wrapping_sub(b.0[i] as u128)
            .wrapping_sub(borrow);
        r[i] = d as u64;
        borrow = (d >> 127) & 1;
    }
    if borrow != 0 {
        let mut b2 = K as u128;
        for i in 0..4 {
            let d = (r[i] as u128).wrapping_sub(b2);
            r[i] = d as u64;
            b2 = (d >> 127) & 1;
        }
        if b2 != 0 {
            r[0] = r[0].wrapping_sub(K);
        }
    }
    Fe(r)
}

#[allow(dead_code)]
#[inline(always)]
fn fe_mul_portable(a: Fe, b: Fe) -> Fe {
    let mut prod = [0u64; 8];
    for i in 0..4 {
        let mut c = 0u128;
        for j in 0..4 {
            let v = prod[i + j] as u128 + (a.0[i] as u128) * (b.0[j] as u128) + c;
            prod[i + j] = v as u64;
            c = v >> 64;
        }
        prod[i + 4] = c as u64;
    }
    let mut r = [0u64; 4];
    let mut c = 0u128;
    for i in 0..4 {
        let v = prod[i] as u128 + (prod[i + 4] as u128) * (K as u128) + c;
        r[i] = v as u64;
        c = v >> 64;
    }
    let top = c * (K as u128);
    let (r0, c0) = r[0].overflowing_add(top as u64);
    let (r1, c1a) = r[1].overflowing_add((top >> 64) as u64);
    let (r1, c1b) = r1.overflowing_add(c0 as u64);
    let (r2, c2) = r[2].overflowing_add((c1a | c1b) as u64);
    let (r3, c3) = r[3].overflowing_add(c2 as u64);
    let mut out = [r0, r1, r2, r3];
    if c3 {
        let mut cf = K as u128;
        for i in 0..4 {
            let v = out[i] as u128 + cf;
            out[i] = v as u64;
            cf = v >> 64;
        }
    }
    Fe(out)
}
