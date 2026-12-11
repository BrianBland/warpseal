//! High-throughput SHA-256 (1-way hardware SHA-NI and 16-way AVX-512 ZMM multi-buffer)
//! with automatic runtime CPU feature dispatch and zero runtime dependencies.
//!
//! # Security Warning
//!
//! Optimized for public inputs (block/transaction/witness hashing, Merkle trees, EVM `0x02`
//! precompile, WebAuthn message hashing).

#![allow(clippy::too_many_arguments)]

const IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

#[inline]
fn compress_scalar(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[inline]
fn sha256_scalar(input: &[u8]) -> [u8; 32] {
    let mut state = IV;
    let mut chunks = input.chunks_exact(64);
    for blk in &mut chunks {
        compress_scalar(&mut state, blk.try_into().unwrap());
    }
    let rem = chunks.remainder();
    let bit_len = (input.len() as u64) * 8;
    let mut pad = [0u8; 64];
    pad[..rem.len()].copy_from_slice(rem);
    pad[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress_scalar(&mut state, &pad);
        pad = [0u8; 64];
    }
    pad[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress_scalar(&mut state, &pad);

    let mut out = [0u8; 32];
    for i in 0..8 {
        out[i * 4..i * 4 + 4].copy_from_slice(&state[i].to_be_bytes());
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_sha_ni() -> bool {
    #[cfg(all(target_feature = "sha", target_feature = "sse4.1"))]
    {
        true
    }
    #[cfg(not(all(target_feature = "sha", target_feature = "sse4.1")))]
    {
        std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1")
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx512_sha() -> bool {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw"
    ))]
    {
        true
    }
    #[cfg(not(all(
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512bw"
    )))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512bw")
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{IV, K};
    use core::arch::x86_64::*;

    /// Hardware SHA-NI single-block compression (`sha256rnds2` + `sha256msg1` + `sha256msg2`).
    #[target_feature(enable = "sha,ssse3,sse4.1")]
    #[inline]
    unsafe fn compress_shani_blocks(
        state0: &mut __m128i,
        state1: &mut __m128i,
        blocks: &[u8],
    ) {
        let shuf = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b_u64 as i64, 0x0405_0607_0001_0203_u64 as i64);
        let mut s0 = *state0; // [a, b, e, f]
        let mut s1 = *state1; // [c, d, g, h]

        let mut offset = 0usize;
        while offset + 64 <= blocks.len() {
            let ptr = blocks.as_ptr().add(offset) as *const __m128i;
            let abef_save = s0;
            let cdgh_save = s1;

            let mut msg0 = _mm_shuffle_epi8(_mm_loadu_si128(ptr), shuf);
            let mut msg1 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(1)), shuf);
            let mut msg2 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(2)), shuf);
            let mut msg3 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(3)), shuf);

            macro_rules! rounds4 {
                ($m:expr, $k_idx:expr) => {{
                    let k = _mm_loadu_si128(K.as_ptr().add($k_idx) as *const __m128i);
                    let msg = _mm_add_epi32($m, k);
                    s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
                    let msg = _mm_shuffle_epi32::<0x0E>(msg);
                    s0 = _mm_sha256rnds2_epu32(s0, s1, msg);
                }};
            }

            macro_rules! sched {
                ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
                    $m0 = _mm_sha256msg1_epu32($m0, $m1);
                    let tmp = _mm_alignr_epi8::<4>($m3, $m2);
                    $m0 = _mm_add_epi32($m0, tmp);
                    $m0 = _mm_sha256msg2_epu32($m0, $m3);
                }};
            }

            // Rounds 0..15
            rounds4!(msg0, 0);
            rounds4!(msg1, 4);
            rounds4!(msg2, 8);
            rounds4!(msg3, 12);
            // Rounds 16..31
            sched!(msg0, msg1, msg2, msg3);
            rounds4!(msg0, 16);
            sched!(msg1, msg2, msg3, msg0);
            rounds4!(msg1, 20);
            sched!(msg2, msg3, msg0, msg1);
            rounds4!(msg2, 24);
            sched!(msg3, msg0, msg1, msg2);
            rounds4!(msg3, 28);
            // Rounds 32..47
            sched!(msg0, msg1, msg2, msg3);
            rounds4!(msg0, 32);
            sched!(msg1, msg2, msg3, msg0);
            rounds4!(msg1, 36);
            sched!(msg2, msg3, msg0, msg1);
            rounds4!(msg2, 40);
            sched!(msg3, msg0, msg1, msg2);
            rounds4!(msg3, 44);
            // Rounds 48..63
            sched!(msg0, msg1, msg2, msg3);
            rounds4!(msg0, 48);
            sched!(msg1, msg2, msg3, msg0);
            rounds4!(msg1, 52);
            sched!(msg2, msg3, msg0, msg1);
            rounds4!(msg2, 56);
            sched!(msg3, msg0, msg1, msg2);
            rounds4!(msg3, 60);

            s0 = _mm_add_epi32(s0, abef_save);
            s1 = _mm_add_epi32(s1, cdgh_save);
            offset += 64;
        }
        *state0 = s0;
        *state1 = s1;
    }

    #[target_feature(enable = "sha,ssse3,sse4.1")]
    #[inline]
    unsafe fn compress_shani_regs(
        s0: &mut __m128i,
        s1: &mut __m128i,
        mut msg0: __m128i,
        mut msg1: __m128i,
        mut msg2: __m128i,
        mut msg3: __m128i,
    ) {
        let abef_save = *s0;
        let cdgh_save = *s1;
        let mut a = *s0;
        let mut b = *s1;
        macro_rules! rounds4 {
            ($m:expr, $k_idx:expr) => {{
                let k = _mm_loadu_si128(K.as_ptr().add($k_idx) as *const __m128i);
                let msg = _mm_add_epi32($m, k);
                b = _mm_sha256rnds2_epu32(b, a, msg);
                let msg = _mm_shuffle_epi32::<0x0E>(msg);
                a = _mm_sha256rnds2_epu32(a, b, msg);
            }};
        }
        macro_rules! sched {
            ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
                $m0 = _mm_sha256msg1_epu32($m0, $m1);
                let tmp = _mm_alignr_epi8::<4>($m3, $m2);
                $m0 = _mm_add_epi32($m0, tmp);
                $m0 = _mm_sha256msg2_epu32($m0, $m3);
            }};
        }
        rounds4!(msg0, 0);
        rounds4!(msg1, 4);
        rounds4!(msg2, 8);
        rounds4!(msg3, 12);
        sched!(msg0, msg1, msg2, msg3);
        rounds4!(msg0, 16);
        sched!(msg1, msg2, msg3, msg0);
        rounds4!(msg1, 20);
        sched!(msg2, msg3, msg0, msg1);
        rounds4!(msg2, 24);
        sched!(msg3, msg0, msg1, msg2);
        rounds4!(msg3, 28);
        sched!(msg0, msg1, msg2, msg3);
        rounds4!(msg0, 32);
        sched!(msg1, msg2, msg3, msg0);
        rounds4!(msg1, 36);
        sched!(msg2, msg3, msg0, msg1);
        rounds4!(msg2, 40);
        sched!(msg3, msg0, msg1, msg2);
        rounds4!(msg3, 44);
        sched!(msg0, msg1, msg2, msg3);
        rounds4!(msg0, 48);
        sched!(msg1, msg2, msg3, msg0);
        rounds4!(msg1, 52);
        sched!(msg2, msg3, msg0, msg1);
        rounds4!(msg2, 56);
        sched!(msg3, msg0, msg1, msg2);
        rounds4!(msg3, 60);
        *s0 = _mm_add_epi32(a, abef_save);
        *s1 = _mm_add_epi32(b, cdgh_save);
    }

    #[target_feature(enable = "sha,ssse3,sse4.1")]
    pub(super) unsafe fn sha256_shani(input: &[u8]) -> [u8; 32] {
        let mut s0 = _mm_set_epi32(IV[0] as i32, IV[1] as i32, IV[4] as i32, IV[5] as i32);
        let mut s1 = _mm_set_epi32(IV[2] as i32, IV[3] as i32, IV[6] as i32, IV[7] as i32);
        let shuf =
            _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b_u64 as i64, 0x0405_0607_0001_0203_u64 as i64);

        if input.len() == 32 {
            let ptr = input.as_ptr() as *const __m128i;
            let m0 = _mm_shuffle_epi8(_mm_loadu_si128(ptr), shuf);
            let m1 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(1)), shuf);
            let m2 = _mm_set_epi32(0, 0, 0, 0x8000_0000_u32 as i32);
            let m3 = _mm_set_epi32(256, 0, 0, 0);
            compress_shani_regs(&mut s0, &mut s1, m0, m1, m2, m3);
        } else if input.len() == 64 {
            let ptr = input.as_ptr() as *const __m128i;
            let m0 = _mm_shuffle_epi8(_mm_loadu_si128(ptr), shuf);
            let m1 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(1)), shuf);
            let m2 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(2)), shuf);
            let m3 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(3)), shuf);
            compress_shani_regs(&mut s0, &mut s1, m0, m1, m2, m3);
            let p0 = _mm_set_epi32(0, 0, 0, 0x8000_0000_u32 as i32);
            let z = _mm_setzero_si128();
            let p3 = _mm_set_epi32(512, 0, 0, 0);
            compress_shani_regs(&mut s0, &mut s1, p0, z, z, p3);
        } else {
            let full_len = input.len() & !63;
            if full_len > 0 {
                compress_shani_blocks(&mut s0, &mut s1, &input[..full_len]);
            }
            let rem = &input[full_len..];
            let bit_len = (input.len() as u64) * 8;
            let mut pad = [0u8; 64];
            pad[..rem.len()].copy_from_slice(rem);
            pad[rem.len()] = 0x80;
            if rem.len() >= 56 {
                compress_shani_blocks(&mut s0, &mut s1, &pad);
                pad = [0u8; 64];
            }
            pad[56..64].copy_from_slice(&bit_len.to_be_bytes());
            compress_shani_blocks(&mut s0, &mut s1, &pad);
        }

        let out_shuf =
            _mm_set_epi64x(0x0001_0203_0405_0607_u64 as i64, 0x0809_0a0b_0c0d_0e0f_u64 as i64);
        let dcba = _mm_unpackhi_epi64(s1, s0);
        let hgfe = _mm_unpacklo_epi64(s1, s0);
        let mut out = [0u8; 32];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, _mm_shuffle_epi8(dcba, out_shuf));
        _mm_storeu_si128(
            out.as_mut_ptr().add(16) as *mut __m128i,
            _mm_shuffle_epi8(hgfe, out_shuf),
        );
        out
    }

    /// 16-way AVX-512 ZMM SHA-256 compression on 16 transposed 16-word message blocks.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw")]
    #[inline]
    unsafe fn compress_x16(state: &mut [__m512i; 8], mut w: [__m512i; 16]) {
        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];

        macro_rules! round {
            ($i:expr, $wi:expr) => {{
                let s1 = _mm512_ternarylogic_epi32::<0x96>(
                    _mm512_ror_epi32::<6>(e),
                    _mm512_ror_epi32::<11>(e),
                    _mm512_ror_epi32::<25>(e),
                );
                // Ch(e, f, g) = (e & f) ^ (~e & g) = 0xCA
                let ch = _mm512_ternarylogic_epi32::<0xCA>(e, f, g);
                let t1 = _mm512_add_epi32(
                    _mm512_add_epi32(h, s1),
                    _mm512_add_epi32(ch, _mm512_add_epi32($wi, _mm512_set1_epi32(K[$i] as i32))),
                );
                let s0 = _mm512_ternarylogic_epi32::<0x96>(
                    _mm512_ror_epi32::<2>(a),
                    _mm512_ror_epi32::<13>(a),
                    _mm512_ror_epi32::<22>(a),
                );
                // Maj(a, b, c) = (a & b) ^ (a & c) ^ (b & c) = 0xE8
                let maj = _mm512_ternarylogic_epi32::<0xE8>(a, b, c);
                let t2 = _mm512_add_epi32(s0, maj);
                h = g;
                g = f;
                f = e;
                e = _mm512_add_epi32(d, t1);
                d = c;
                c = b;
                b = a;
                a = _mm512_add_epi32(t1, t2);
            }};
        }

        macro_rules! sched {
            ($idx:expr) => {{
                let w15 = w[($idx + 1) & 15];
                let w2 = w[($idx + 14) & 15];
                let w7 = w[($idx + 9) & 15];
                let s0 = _mm512_ternarylogic_epi32::<0x96>(
                    _mm512_ror_epi32::<7>(w15),
                    _mm512_ror_epi32::<18>(w15),
                    _mm512_srli_epi32::<3>(w15),
                );
                let s1 = _mm512_ternarylogic_epi32::<0x96>(
                    _mm512_ror_epi32::<17>(w2),
                    _mm512_ror_epi32::<19>(w2),
                    _mm512_srli_epi32::<10>(w2),
                );
                w[$idx] = _mm512_add_epi32(
                    _mm512_add_epi32(w[$idx], s0),
                    _mm512_add_epi32(w7, s1),
                );
                w[$idx]
            }};
        }

        // First 16 rounds directly from message words w[0..16]
        for i in 0..16 {
            round!(i, w[i]);
        }
        // Remaining 48 rounds with rolling 16-word circular schedule
        for r in 16..64 {
            let wi = sched!(r & 15);
            round!(r, wi);
        }

        state[0] = _mm512_add_epi32(state[0], a);
        state[1] = _mm512_add_epi32(state[1], b);
        state[2] = _mm512_add_epi32(state[2], c);
        state[3] = _mm512_add_epi32(state[3], d);
        state[4] = _mm512_add_epi32(state[4], e);
        state[5] = _mm512_add_epi32(state[5], f);
        state[6] = _mm512_add_epi32(state[6], g);
        state[7] = _mm512_add_epi32(state[7], h);
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw")]
    #[inline]
    unsafe fn init_state_x16() -> [__m512i; 8] {
        [
            _mm512_set1_epi32(IV[0] as i32),
            _mm512_set1_epi32(IV[1] as i32),
            _mm512_set1_epi32(IV[2] as i32),
            _mm512_set1_epi32(IV[3] as i32),
            _mm512_set1_epi32(IV[4] as i32),
            _mm512_set1_epi32(IV[5] as i32),
            _mm512_set1_epi32(IV[6] as i32),
            _mm512_set1_epi32(IV[7] as i32),
        ]
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw")]
    #[inline]
    unsafe fn bswap32_zmm(v: __m512i) -> __m512i {
        let mask = _mm512_set_epi64(
            0x0c0d_0e0f_0809_0a0b_u64 as i64,
            0x0405_0607_0001_0203_u64 as i64,
            0x0c0d_0e0f_0809_0a0b_u64 as i64,
            0x0405_0607_0001_0203_u64 as i64,
            0x0c0d_0e0f_0809_0a0b_u64 as i64,
            0x0405_0607_0001_0203_u64 as i64,
            0x0c0d_0e0f_0809_0a0b_u64 as i64,
            0x0405_0607_0001_0203_u64 as i64,
        );
        _mm512_shuffle_epi8(v, mask)
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512bw")]
    #[inline]
    unsafe fn store_digests_x16(state: &[__m512i; 8]) -> [[u8; 32]; 16] {
        // Vectorized bswap + 8x16 -> 16x8 scatter via AVX-512 4x4 in-lane transpose
        let mut s = [
            bswap32_zmm(state[0]),
            bswap32_zmm(state[1]),
            bswap32_zmm(state[2]),
            bswap32_zmm(state[3]),
            bswap32_zmm(state[4]),
            bswap32_zmm(state[5]),
            bswap32_zmm(state[6]),
            bswap32_zmm(state[7]),
        ];
        // Transpose (s0..s3) and (s4..s7) within each 128-bit lane (4 lanes x 4 words!)
        macro_rules! tr4 {
            ($r0:expr, $r1:expr, $r2:expr, $r3:expr) => {{
                let t0 = _mm512_unpacklo_epi32($r0, $r1);
                let t1 = _mm512_unpackhi_epi32($r0, $r1);
                let t2 = _mm512_unpacklo_epi32($r2, $r3);
                let t3 = _mm512_unpackhi_epi32($r2, $r3);
                $r0 = _mm512_unpacklo_epi64(t0, t2);
                $r1 = _mm512_unpackhi_epi64(t0, t2);
                $r2 = _mm512_unpacklo_epi64(t1, t3);
                $r3 = _mm512_unpackhi_epi64(t1, t3);
            }};
        }
        tr4!(s[0], s[1], s[2], s[3]);
        tr4!(s[4], s[5], s[6], s[7]);
        // Now s[0] holds words 0..3 of lanes (0, 4, 8, 12), s[4] holds words 4..7 of lanes (0, 4, 8, 12), etc.!
        let mut out = core::mem::MaybeUninit::<[[u8; 32]; 16]>::uninit();
        let base = out.as_mut_ptr() as *mut __m128i;
        for row in 0..4usize {
            let lo = s[row];
            let hi = s[row + 4];
            // Extract the 4 128-bit chunks for lanes row, row+4, row+8, row+12
            _mm_storeu_si128(base.add(row * 2), _mm512_castsi512_si128(lo));
            _mm_storeu_si128(base.add(row * 2 + 1), _mm512_castsi512_si128(hi));
            _mm_storeu_si128(base.add((row + 4) * 2), _mm512_extracti32x4_epi32::<1>(lo));
            _mm_storeu_si128(base.add((row + 4) * 2 + 1), _mm512_extracti32x4_epi32::<1>(hi));
            _mm_storeu_si128(base.add((row + 8) * 2), _mm512_extracti32x4_epi32::<2>(lo));
            _mm_storeu_si128(base.add((row + 8) * 2 + 1), _mm512_extracti32x4_epi32::<2>(hi));
            _mm_storeu_si128(base.add((row + 12) * 2), _mm512_extracti32x4_epi32::<3>(lo));
            _mm_storeu_si128(base.add((row + 12) * 2 + 1), _mm512_extracti32x4_epi32::<3>(hi));
        }
        out.assume_init()
    }

    /// Vectorized load + transpose of 16 contiguous 32-byte slices into 8 big-endian ZMM word vectors.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw")]
    #[inline]
    unsafe fn load_32b_x16_transposed(inputs: &[[u8; 32]; 16]) -> [__m512i; 8] {
        let base = inputs.as_ptr() as *const __m128i;
        let mut r = [_mm512_setzero_si512(); 8];
        for row in 0..4usize {
            // Pack lanes (row, row+4, row+8, row+12) into 128-bit chunks 0..3
            let lo0 = _mm_loadu_si128(base.add(row * 2));
            let hi0 = _mm_loadu_si128(base.add(row * 2 + 1));
            let lo1 = _mm_loadu_si128(base.add((row + 4) * 2));
            let hi1 = _mm_loadu_si128(base.add((row + 4) * 2 + 1));
            let lo2 = _mm_loadu_si128(base.add((row + 8) * 2));
            let hi2 = _mm_loadu_si128(base.add((row + 8) * 2 + 1));
            let lo3 = _mm_loadu_si128(base.add((row + 12) * 2));
            let hi3 = _mm_loadu_si128(base.add((row + 12) * 2 + 1));
            let mut zlo = _mm512_castsi128_si512(lo0);
            zlo = _mm512_inserti32x4::<1>(zlo, lo1);
            zlo = _mm512_inserti32x4::<2>(zlo, lo2);
            zlo = _mm512_inserti32x4::<3>(zlo, lo3);
            let mut zhi = _mm512_castsi128_si512(hi0);
            zhi = _mm512_inserti32x4::<1>(zhi, hi1);
            zhi = _mm512_inserti32x4::<2>(zhi, hi2);
            zhi = _mm512_inserti32x4::<3>(zhi, hi3);
            r[row] = bswap32_zmm(zlo);
            r[row + 4] = bswap32_zmm(zhi);
        }
        macro_rules! tr4 {
            ($r0:expr, $r1:expr, $r2:expr, $r3:expr) => {{
                let t0 = _mm512_unpacklo_epi32($r0, $r1);
                let t1 = _mm512_unpackhi_epi32($r0, $r1);
                let t2 = _mm512_unpacklo_epi32($r2, $r3);
                let t3 = _mm512_unpackhi_epi32($r2, $r3);
                $r0 = _mm512_unpacklo_epi64(t0, t2);
                $r1 = _mm512_unpackhi_epi64(t0, t2);
                $r2 = _mm512_unpacklo_epi64(t1, t3);
                $r3 = _mm512_unpackhi_epi64(t1, t3);
            }};
        }
        tr4!(r[0], r[1], r[2], r[3]);
        tr4!(r[4], r[5], r[6], r[7]);
        r
    }

    /// 16-way AVX-512 ZMM SHA-256 for fixed-length inputs `[[u8; N]; 16]`.
    #[target_feature(enable = "avx512f,avx512vl,avx512bw")]
    pub(super) unsafe fn sha256_fixed_x16_avx512<const N: usize>(
        inputs: &[[u8; N]; 16],
    ) -> [[u8; 32]; 16] {
        let mut state = init_state_x16();

        if N == 32 {
            let inp32: &[[u8; 32]; 16] = &*(inputs.as_ptr() as *const [[u8; 32]; 16]);
            let d = load_32b_x16_transposed(inp32);
            let z = _mm512_setzero_si512();
            let w = [
                d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
                _mm512_set1_epi32(0x8000_0000_u32 as i32),
                z, z, z, z, z, z,
                _mm512_set1_epi32(256),
            ];
            compress_x16(&mut state, w);
            return store_digests_x16(&state);
        }

        let full_blocks = N / 64;
        let bit_len = (N as u64) * 8;

        for blk in 0..full_blocks {
            let mut w_arr = [[0u32; 16]; 16];
            let base = blk * 64;
            for lane in 0..16 {
                let s = &inputs[lane][base..base + 64];
                for word in 0..16 {
                    w_arr[word][lane] =
                        u32::from_be_bytes(s[word * 4..word * 4 + 4].try_into().unwrap());
                }
            }
            let mut w = [_mm512_setzero_si512(); 16];
            for word in 0..16 {
                w[word] = _mm512_loadu_si512(w_arr[word].as_ptr() as *const __m512i);
            }
            compress_x16(&mut state, w);
        }

        let rem_len = N - full_blocks * 64;
        if rem_len == 0 {
            let z = _mm512_setzero_si512();
            let mut w2 = [z; 16];
            w2[0] = _mm512_set1_epi32(0x8000_0000_u32 as i32);
            w2[14] = _mm512_set1_epi32((bit_len >> 32) as i32);
            w2[15] = _mm512_set1_epi32(bit_len as i32);
            compress_x16(&mut state, w2);
            return store_digests_x16(&state);
        }

        // General final 1 or 2 padded blocks
        let mut pads = [[0u8; 64]; 16];
        let base = full_blocks * 64;
        for lane in 0..16 {
            pads[lane][..rem_len].copy_from_slice(&inputs[lane][base..]);
            pads[lane][rem_len] = 0x80;
            if rem_len < 56 {
                pads[lane][56..64].copy_from_slice(&bit_len.to_be_bytes());
            }
        }
        let mut w_arr = [[0u32; 16]; 16];
        for lane in 0..16 {
            for word in 0..16 {
                w_arr[word][lane] =
                    u32::from_be_bytes(pads[lane][word * 4..word * 4 + 4].try_into().unwrap());
            }
        }
        let mut w = [_mm512_setzero_si512(); 16];
        for word in 0..16 {
            w[word] = _mm512_loadu_si512(w_arr[word].as_ptr() as *const __m512i);
        }
        compress_x16(&mut state, w);

        if rem_len >= 56 {
            let z = _mm512_setzero_si512();
            let mut w2 = [z; 16];
            w2[14] = _mm512_set1_epi32((bit_len >> 32) as i32);
            w2[15] = _mm512_set1_epi32(bit_len as i32);
            compress_x16(&mut state, w2);
        }

        store_digests_x16(&state)
    }
}

/// Compute SHA-256 of an arbitrary byte slice.
///
/// Dispatches to hardware SHA-NI (`sha256rnds2`) at runtime on x86-64 CPUs that support it,
/// falling back to portable scalar SHA-256 otherwise.
#[inline]
pub fn sha256(input: &[u8]) -> [u8; 32] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sha_ni() {
            return unsafe { x86::sha256_shani(input) };
        }
    }
    sha256_scalar(input)
}

/// Compute 16 fixed-length SHA-256 digests in parallel.
///
/// Dispatches to 16-way AVX-512 ZMM (`vpternlogd` + `vprord`) at runtime on x86-64 CPUs
/// supporting `avx512f + avx512vl + avx512bw`.
#[inline]
pub fn sha256_fixed_x16<const N: usize>(inputs: &[[u8; N]; 16]) -> [[u8; 32]; 16] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_sha() {
            return unsafe { x86::sha256_fixed_x16_avx512(inputs) };
        }
    }
    let mut out = [[0u8; 32]; 16];
    for i in 0..16 {
        out[i] = sha256(&inputs[i]);
    }
    out
}

/// Compute SHA-256 over an arbitrary-length slice of fixed-size `N`-byte inputs.
pub fn sha256_fixed_batch<const N: usize>(inputs: &[[u8; N]], out: &mut [[u8; 32]]) {
    let n = inputs.len();
    assert_eq!(out.len(), n);
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    if has_avx512_sha() {
        while i + 16 <= n {
            let chunk: &[[u8; N]; 16] = inputs[i..i + 16].try_into().unwrap();
            let res = unsafe { x86::sha256_fixed_x16_avx512(chunk) };
            out[i..i + 16].copy_from_slice(&res);
            i += 16;
        }
    }
    while i < n {
        out[i] = sha256(&inputs[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use sha2::Digest;

    #[test]
    fn sha256_all_lengths_vs_sha2_and_awslc() {
        let mut rng = StdRng::seed_from_u64(0x54A2_5600);
        for len in 0..=420 {
            let mut buf = vec![0u8; len];
            rng.fill(&mut buf[..]);
            let got = sha256(&buf);
            let exp_sha2: [u8; 32] = sha2::Sha256::digest(&buf).into();
            let exp_awslc = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, &buf);
            assert_eq!(got, exp_sha2, "sha256 mismatch vs sha2 at len={len}");
            assert_eq!(got, exp_awslc.as_ref(), "sha256 mismatch vs aws-lc at len={len}");
            assert_eq!(got, sha256_scalar(&buf), "sha256 mismatch vs scalar at len={len}");
        }
    }

    #[test]
    fn sha256_fixed_x16_vs_sha2() {
        let mut rng = StdRng::seed_from_u64(0x54A2_5616);
        macro_rules! check_n {
            ($n:expr) => {{
                let mut inputs = [[0u8; $n]; 16];
                for lane in 0..16 {
                    rng.fill(&mut inputs[lane][..]);
                }
                let got = sha256_fixed_x16(&inputs);
                for lane in 0..16 {
                    let exp: [u8; 32] = sha2::Sha256::digest(&inputs[lane]).into();
                    assert_eq!(got[lane], exp, "x16 mismatch for N={} lane={}", $n, lane);
                }
            }};
        }
        check_n!(0);
        check_n!(32);
        check_n!(55);
        check_n!(56);
        check_n!(64);
        check_n!(128);
        check_n!(200);
    }
}
