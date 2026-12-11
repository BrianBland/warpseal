//! Zero-dependency SHA-512 (portable 1-way + 8-way AVX-512 ZMM) for Ed25519 challenge hashing.

#![allow(clippy::too_many_arguments)]

const IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const K: [u64; 80] = [
    0x428a_2f98_d728_ae22, 0x7137_4491_23ef_65cd, 0xb5c0_fbcf_ec4d_3b2f, 0xe9b5_dba5_8189_dbbc,
    0x3956_c25b_f348_b538, 0x59f1_11f1_b605_d019, 0x923f_82a4_af19_4f9b, 0xab1c_5ed5_da6d_8118,
    0xd807_aa98_a303_0242, 0x1283_5b01_4570_6fbe, 0x2431_85be_4ee4_b28c, 0x550c_7dc3_d5ff_b4e2,
    0x72be_5d74_f27b_896f, 0x80de_b1fe_3b16_96b1, 0x9bdc_06a7_25c7_1235, 0xc19b_f174_cf69_2694,
    0xe49b_69c1_9ef1_4ad2, 0xefbe_4786_384f_25e3, 0x0fc1_9dc6_8b8c_d5b5, 0x240c_a1cc_77ac_9c65,
    0x2de9_2c6f_592b_0275, 0x4a74_84aa_6ea6_e483, 0x5cb0_a9dc_bd41_fbd4, 0x76f9_88da_8311_53b5,
    0x983e_5152_ee66_dfab, 0xa831_c66d_2db4_3210, 0xb003_27c8_98fb_213f, 0xbf59_7fc7_beef_0ee4,
    0xc6e0_0bf3_3da8_8fc2, 0xd5a7_9147_930a_a725, 0x06ca_6351_e003_826f, 0x1429_2967_0a0e_6e70,
    0x27b7_0a85_46d2_2ffc, 0x2e1b_2138_5c26_c926, 0x4d2c_6dfc_5ac4_2aed, 0x5338_0d13_9d95_b3df,
    0x650a_7354_8baf_63de, 0x766a_0abb_3c77_b2a8, 0x81c2_c92e_47ed_aee6, 0x9272_2c85_1482_353b,
    0xa2bf_e8a1_4cf1_0364, 0xa81a_664b_bc42_3001, 0xc24b_8b70_d0f8_9791, 0xc76c_51a3_0654_be30,
    0xd192_e819_d6ef_5218, 0xd699_0624_5565_a910, 0xf40e_3585_5771_202a, 0x106a_a070_32bb_d1b8,
    0x19a4_c116_b8d2_d0c8, 0x1e37_6c08_5141_ab53, 0x2748_774c_df8e_eb99, 0x34b0_bcb5_e19b_48a8,
    0x391c_0cb3_c5c9_5a63, 0x4ed8_aa4a_e341_8acb, 0x5b9c_ca4f_7763_e373, 0x682e_6ff3_d6b2_b8a3,
    0x748f_82ee_5def_b2fc, 0x78a5_636f_4317_2f60, 0x84c8_7814_a1f0_ab72, 0x8cc7_0208_1a64_39ec,
    0x90be_fffa_2363_1e28, 0xa450_6ceb_de82_bde9, 0xbef9_a3f7_b2c6_7915, 0xc671_78f2_e372_532b,
    0xca27_3ece_ea26_619c, 0xd186_b8c7_21c0_c207, 0xeada_7dd6_cde0_eb1e, 0xf57d_4f7f_ee6e_d178,
    0x06f0_67aa_7217_6fba, 0x0a63_7dc5_a2c8_98a6, 0x113f_9804_bef9_0dae, 0x1b71_0b35_131c_471b,
    0x28db_77f5_2304_7d84, 0x32ca_ab7b_40c7_2493, 0x3c9e_be0a_15c9_bebc, 0x431d_67c4_9c10_0d4c,
    0x4cc5_d4be_cb3e_42b6, 0x597f_299c_fc65_7e2a, 0x5fcb_6fab_3ad6_faec, 0x6c44_198c_4a47_5817,
];

#[inline]
fn compress_scalar(state: &mut [u64; 8], block: &[u8; 128]) {
    let mut w = [0u64; 80];
    for i in 0..16 {
        w[i] = u64::from_be_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
    }
    for i in 16..80 {
        let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
        let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..80 {
        let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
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

/// Compute `SHA-512(r || a || msg)` without allocating.
#[inline]
pub(crate) fn sha512_ram(r: &[u8; 32], a: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    let mut state = IV;
    let total_len = 64u128 + msg.len() as u128;
    let mut buf = [0u8; 128];
    buf[0..32].copy_from_slice(r);
    buf[32..64].copy_from_slice(a);

    let first_take = msg.len().min(64);
    buf[64..64 + first_take].copy_from_slice(&msg[..first_take]);
    let mut filled = 64 + first_take;
    let mut rem = &msg[first_take..];

    if filled == 128 {
        compress_scalar(&mut state, &buf);
        let mut chunks = rem.chunks_exact(128);
        for blk in &mut chunks {
            compress_scalar(&mut state, blk.try_into().unwrap());
        }
        rem = chunks.remainder();
        buf[..rem.len()].copy_from_slice(rem);
        filled = rem.len();
    }

    // Pad
    buf[filled] = 0x80;
    for b in &mut buf[filled + 1..] {
        *b = 0;
    }
    if filled >= 112 {
        compress_scalar(&mut state, &buf);
        buf = [0u8; 128];
    }
    buf[112..128].copy_from_slice(&(total_len * 8).to_be_bytes());
    compress_scalar(&mut state, &buf);

    let mut out = [0u8; 64];
    for i in 0..8 {
        out[i * 8..i * 8 + 8].copy_from_slice(&state[i].to_be_bytes());
    }
    out
}

/// 8-way AVX-512 ZMM `SHA-512(r[i] || a[i] || msg[i])` for equal-length messages (or falls back per-lane).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512ifma")]
pub(crate) unsafe fn sha512_ram_x8_avx512(
    rs: &[[u8; 32]; 8],
    as_: &[[u8; 32]; 8],
    msgs: &[&[u8]; 8],
) -> [[u8; 64]; 8] {
    use core::arch::x86_64::*;

    // Check if all 8 messages have the same length (fast lockstep 8-way path)
    let mlen = msgs[0].len();
    let mut same_len = true;
    for i in 1..8 {
        if msgs[i].len() != mlen {
            same_len = false;
            break;
        }
    }
    if !same_len {
        let mut out = [[0u8; 64]; 8];
        for i in 0..8 {
            out[i] = sha512_ram(&rs[i], &as_[i], msgs[i]);
        }
        return out;
    }

    let mut state = [
        _mm512_set1_epi64(IV[0] as i64),
        _mm512_set1_epi64(IV[1] as i64),
        _mm512_set1_epi64(IV[2] as i64),
        _mm512_set1_epi64(IV[3] as i64),
        _mm512_set1_epi64(IV[4] as i64),
        _mm512_set1_epi64(IV[5] as i64),
        _mm512_set1_epi64(IV[6] as i64),
        _mm512_set1_epi64(IV[7] as i64),
    ];

    #[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512ifma")]
    unsafe fn compress_x8(state: &mut [__m512i; 8], mut w: [__m512i; 16]) {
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
                let s1 = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_ror_epi64::<14>(e),
                    _mm512_ror_epi64::<18>(e),
                    _mm512_ror_epi64::<41>(e),
                );
                let ch = _mm512_ternarylogic_epi64::<0xCA>(e, f, g);
                let t1 = _mm512_add_epi64(
                    _mm512_add_epi64(h, s1),
                    _mm512_add_epi64(ch, _mm512_add_epi64($wi, _mm512_set1_epi64(K[$i] as i64))),
                );
                let s0 = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_ror_epi64::<28>(a),
                    _mm512_ror_epi64::<34>(a),
                    _mm512_ror_epi64::<39>(a),
                );
                let maj = _mm512_ternarylogic_epi64::<0xE8>(a, b, c);
                let t2 = _mm512_add_epi64(s0, maj);
                h = g;
                g = f;
                f = e;
                e = _mm512_add_epi64(d, t1);
                d = c;
                c = b;
                b = a;
                a = _mm512_add_epi64(t1, t2);
            }};
        }

        for i in 0..16 {
            round!(i, w[i]);
        }
        for r in 16..80 {
            let idx = r & 15;
            let w15 = w[(idx + 1) & 15];
            let w2 = w[(idx + 14) & 15];
            let w7 = w[(idx + 9) & 15];
            let s0 = _mm512_ternarylogic_epi64::<0x96>(
                _mm512_ror_epi64::<1>(w15),
                _mm512_ror_epi64::<8>(w15),
                _mm512_srli_epi64::<7>(w15),
            );
            let s1 = _mm512_ternarylogic_epi64::<0x96>(
                _mm512_ror_epi64::<19>(w2),
                _mm512_ror_epi64::<61>(w2),
                _mm512_srli_epi64::<6>(w2),
            );
            w[idx] = _mm512_add_epi64(_mm512_add_epi64(w[idx], s0), _mm512_add_epi64(w7, s1));
            round!(r, w[idx]);
        }

        state[0] = _mm512_add_epi64(state[0], a);
        state[1] = _mm512_add_epi64(state[1], b);
        state[2] = _mm512_add_epi64(state[2], c);
        state[3] = _mm512_add_epi64(state[3], d);
        state[4] = _mm512_add_epi64(state[4], e);
        state[5] = _mm512_add_epi64(state[5], f);
        state[6] = _mm512_add_epi64(state[6], g);
        state[7] = _mm512_add_epi64(state[7], h);
    }

    let total_len = 64usize + mlen;
    let total_bits = (total_len as u128) * 8;
    let n_blocks = (total_len + 17 + 127) / 128;

    let mut blk_bufs = [[0u8; 128]; 8];
    for blk in 0..n_blocks {
        let start = blk * 128;
        for lane in 0..8 {
            blk_bufs[lane].fill(0);
            let buf = &mut blk_bufs[lane];
            if blk == 0 {
                buf[..32].copy_from_slice(&rs[lane]);
                buf[32..64].copy_from_slice(&as_[lane]);
            }
            let dst = 64usize.saturating_sub(start);
            let src = start.saturating_sub(64).min(mlen);
            let take = (128 - dst).min(mlen - src);
            buf[dst..dst + take].copy_from_slice(&msgs[lane][src..src + take]);
            if total_len / 128 == blk {
                buf[total_len % 128] = 0x80;
            }
            if blk + 1 == n_blocks {
                blk_bufs[lane][112..128].copy_from_slice(&total_bits.to_be_bytes());
            }
        }
        let mut w_arr = [[0u64; 8]; 16];
        for lane in 0..8 {
            for word in 0..16 {
                w_arr[word][lane] =
                    u64::from_be_bytes(blk_bufs[lane][word * 8..word * 8 + 8].try_into().unwrap());
            }
        }
        let mut w = [_mm512_setzero_si512(); 16];
        for word in 0..16 {
            w[word] = _mm512_loadu_si512(w_arr[word].as_ptr() as *const __m512i);
        }
        compress_x8(&mut state, w);
    }

    let mut out_words = [[0u64; 8]; 8];
    for i in 0..8 {
        _mm512_storeu_si512(out_words[i].as_mut_ptr() as *mut __m512i, state[i]);
    }
    let mut out = [[0u8; 64]; 8];
    for lane in 0..8 {
        for word in 0..8 {
            out[lane][word * 8..word * 8 + 8]
                .copy_from_slice(&out_words[word][lane].to_be_bytes());
        }
    }
    out
}
