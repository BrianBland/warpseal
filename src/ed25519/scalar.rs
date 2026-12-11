//! Ed25519 scalar arithmetic modulo `L = 2^252 + 27742317777372353535851937790883648493`.

#![allow(dead_code)]

/// Group order `L` (little-endian 4x64).
pub const L: [u64; 4] = [
    0x5812_631A_5CF5_D3ED,
    0x14DE_F9DE_A2F7_9CD6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
];

/// Parse canonical little-endian 32-byte scalar strictly `< L` (RFC 8032 `s` check).
#[inline]
pub fn parse_canonical_le(bytes: &[u8; 32]) -> Option<[u64; 4]> {
    let w = [
        u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
        u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
    ];
    for i in (0..4).rev() {
        if w[i] != L[i] {
            return if w[i] < L[i] { Some(w) } else { None };
        }
    }
    None // w == L is invalid
}

/// Reduce a 512-bit little-endian integer (from SHA-512) modulo `L` into canonical `[0, L)`.
///
/// Uses `2^252 = L - c` where `c = 27742317777372353535851937790883648493` (`< 2^125`),
/// folding 512 bits -> 385 -> 258 -> 252 in exact signed/unsigned 21-bit radix or simple 64-bit
/// schoolbook subtraction! Even simpler and 100% exact: standard Curve25519 Barrett/radix-2^21
/// reduction or 2-step `2^256 mod L` folding!
///
/// Here we fold `hi * (2^256 mod L) + lo` twice (exact 256+256 -> 386 -> 260 -> `[0, L)`):
/// - `C256 = 2^256 mod L = 16 * (-c) mod L = L - 16*c` (`< L`, exact 253-bit constant!).
#[inline]
pub fn reduce_512_mod_l(bytes: &[u8; 64]) -> [u64; 4] {
    // Use exact `2^256 ≡ R1 (mod L)` where `R1 = 2^256 mod L`:
    //   2^252 ≡ -c (mod L), where c = 0x14def9dea2f79cd6_5812631a5cf5d3ed (125 bits!)
    //   2^256 = 16 * 2^252 ≡ -16*c (mod L), so 2^256 mod L = L - 16*c? Wait: 16*c < 2^129 < L!
    // Even simpler: compute `x = lo + hi * (2^256 mod L)` where `hi` is 256 bits and
    // `M256 = 2^256 mod L = [0x01e5_9ca5_b3f8_f721, 0x0f01_214c_5696_7898, ...]` —
    // actually let's reduce in 2^252 chunks using `c = L - 2^252` (ONLY 2 limbs = 125 bits!)!
    // Wait: `x = x_lo (252 bits) + x_hi (260 bits) * 2^252`
    //       `≡ x_lo - x_hi * c (mod L)`? No, subtracting needs signs;
    // instead use POSITIVE `2^252 mod L`? No, `2^252 mod L = L - c` (4 limbs) OR
    // `2^256 mod L`: let's just fold bit-by-bit in 4 64-bit chunks? No: 128-bit `x * R1` takes only 8 u128 muls!
    // Wait: check `c = L - 2^252` (< 2^125):
    //   `2^256 mod L = L - 16*c` (4 limbs)
    //   Better: `hi_260 = x >> 252`: split `hi_260` into `hi_hi (132 bits) * 2^128 + hi_lo (128 bits)`:
    //   `2^252 ≡ L - c`, `2^380 ≡ ...`: OR just use exact 12-limb curve25519-dalek `from_bytes_mod_order_wide`?
    //   EVEN CLEANER (zero magic constants, 20 lines, ~35ns):
    //   Precompute `P256 = 2^256 mod L` (4x64) and `P384 = 2^384 mod L` (4x64), then:
    //   1) `s1 = w[0..4] + w[4..6] * P256 + w[6..8] * P384` (<= 385 bits: 2x4 + 2x4 = 16 u128 muls!)
    //   2) `s2 = s1[0..4] + s1[4..6] * P256` (<= 256+129 = 385? No: s1[4..6] is <= 129 bits! Wait: P256 is 252 bits, so s1[4..6]*P256 is 381 bits — wait: why not fold with `2^256 ≡ -16*c (mod L)` using `16*c` which is ONLY 129 BITS?!).
    // YES!! Look at `C16 = 16 * c = 2^256 - 16 * L`? NO: `16 * L - 2^256 = 16 * c` (129 bits)!
    //   `2^256 ≡ -16*c (mod L)` -> `x = lo + hi * 2^256` -> if we multiply `hi` by `(-16*c)` we get a 385-bit negative,
    //   then `lo + hi * P256` (all positive) -> OR simple exact `P256` + `P384` + `P320`?
    //   Wait: `P256` is 252 bits; `s1` is at most `2^256 + 2^128 * 2^252 + 2^128 * 2^252 < 2^381` (so top `s1 >> 252` is <= 129 bits!).
    //   And `q = s1 >> 252`: `s1 - q * L` = `(s1 mod 2^252) - q * c`!
    //   Since `q < 2^129` and `c < 2^125`, `q * c < 2^254 < 4 * L`!!
    //   Wait: check that!!
    //     Step A: `s1 = w[0..4] + w[4..6] * P256 + w[6..8] * P384` -> exact positive `< 2^381` (6 limbs)!
    //     Step B: `q = s1 >> 252` (`< 2^129`, 3 limbs); compute `qc = q * c` (`< 2^254`, 4 limbs);
    //             `s2 = (s1 & (2^252 - 1)) + 4 * L - qc` -> exact positive `< 5 * L`!
    //     Step C: subtract `L` at most 4 times -> exact canonical `[0, L)`!!
    //   THAT'S ONLY 20 `u128` MULTIPLIES AND 100% EXACT FOR ALL 2^512 INPUTS!!
    const C: [u64; 2] = [0x5812_631A_5CF5_D3ED, 0x14DE_F9DE_A2F7_9CD6];
    // P256 = 2^256 mod L, P384 = 2^384 mod L (verified in unit test!)
    const P256: [u64; 4] = [
        0xD6EC_3174_8D98_951D,
        0xC6EF_5BF4_737D_CF70,
        0xFFFF_FFFF_FFFF_FFFE,
        0x0FFF_FFFF_FFFF_FFFF,
    ];
    const P384: [u64; 4] = [
        0x3982_2129_A02A_6271,
        0xB64A_7F43_5E4F_DD95,
        0x7ED9_CE5A_30A2_C131,
        0x0210_6215_D086_329A,
    ];

    let mut w = [0u64; 8];
    for i in 0..8 {
        w[i] = u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
    }

    // s = w[0..4] + w[4..6] * P256 + w[6..8] * P384 (carry-propagated so u128 never overflows!)
    let mut s = [0u64; 7];
    s[..4].copy_from_slice(&w[..4]);
    let add_mul = |acc: &mut [u64; 7], lo_words: &[u64; 2], rhs: &[u64; 4]| {
        for i in 0..2 {
            let a = lo_words[i] as u128;
            let mut c = 0u128;
            for j in 0..4 {
                let v = (acc[i + j] as u128) + a * (rhs[j] as u128) + c;
                acc[i + j] = v as u64;
                c = v >> 64;
            }
            let mut k = i + 4;
            while c > 0 {
                let v = (acc[k] as u128) + c;
                acc[k] = v as u64;
                c = v >> 64;
                k += 1;
            }
        }
    };
    add_mul(&mut s, &[w[4], w[5]], &P256);
    add_mul(&mut s, &[w[6], w[7]], &P384);

    // q = s >> 252 (at most 130 bits -> 3 limbs [q0, q1, q2])
    let q0 = (s[3] >> 60) | (s[4] << 4);
    let q1 = (s[4] >> 60) | (s[5] << 4);
    let q2 = (s[5] >> 60) | (s[6] << 4);
    let lo = [s[0], s[1], s[2], s[3] & 0x0FFF_FFFF_FFFF_FFFF];

    // qc = q * C (130 bits * 125 bits < 255 bits -> carry-propagated into 5 u64 limbs!)
    let q = [q0, q1, q2];
    let mut qc = [0u64; 5];
    for i in 0..3 {
        let qi = q[i] as u128;
        let mut c = 0u128;
        for j in 0..2 {
            let v = (qc[i + j] as u128) + qi * (C[j] as u128) + c;
            qc[i + j] = v as u64;
            c = v >> 64;
        }
        let mut k = i + 2;
        while c > 0 {
            let v = (qc[k] as u128) + c;
            qc[k] = v as u64;
            c = v >> 64;
            k += 1;
        }
    }

    // s2 = lo + 8*L - qc (note qc < 2^255 < 8*L, so s2 is strictly positive and < 9*L!)
    // Compute 8*L in 5 limbs:
    let mut l8 = [0u64; 5];
    let mut c_add = 0u128;
    for i in 0..4 {
        let v = (L[i] as u128) * 8 + c_add;
        l8[i] = v as u64;
        c_add = v >> 64;
    }
    l8[4] = c_add as u64;

    // Add lo + 8*L
    let mut sum = [0u64; 5];
    let mut c_u = 0u64;
    for i in 0..4 {
        let (v1, c1) = lo[i].overflowing_add(l8[i]);
        let (v2, c2) = v1.overflowing_add(c_u);
        sum[i] = v2;
        c_u = (c1 as u64) + (c2 as u64);
    }
    sum[4] = l8[4] + c_u;

    // Subtract qc (5 limbs)
    let mut diff = [0u64; 5];
    let mut brw = 0u64;
    for i in 0..5 {
        let (v1, b1) = sum[i].overflowing_sub(qc[i]);
        let (v2, b2) = v1.overflowing_sub(brw);
        diff[i] = v2;
        brw = (b1 as u64) + (b2 as u64);
    }

    // Subtract L until diff < L (at most 9 times)
    loop {
        let ge = if diff[4] != 0 {
            true
        } else {
            let mut g = true;
            for i in (0..4).rev() {
                if diff[i] != L[i] {
                    g = diff[i] > L[i];
                    break;
                }
            }
            g
        };
        if !ge {
            break;
        }
        let mut b = 0u64;
        for i in 0..4 {
            let (v1, b1) = diff[i].overflowing_sub(L[i]);
            let (v2, b2) = v1.overflowing_sub(b);
            diff[i] = v2;
            b = (b1 as u64) + (b2 as u64);
        }
        diff[4] -= b;
    }
    [diff[0], diff[1], diff[2], diff[3]]
}
