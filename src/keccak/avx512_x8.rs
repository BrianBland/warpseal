//! Eight-way AVX-512F+VL+BW Keccak-256 batch engine.
//!
//! Uses balanced 2-level column parity (`30 vpternlogq` per round), pruned final Round 23,
//! sparse Round 0 with unnormalized `[0, 2, 1, 3, 4, 6, 5, 7]` vectorized load/store for
//! 32-byte batches, and a dedicated fused 64-byte Ethereum address extractor.

#![cfg(target_arch = "x86_64")]

use super::{KECCAK_PAD, KECCAK256_RATE, RC};
use core::{arch::x86_64::*, mem::transmute, ptr};

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn splat(x: u64) -> __m512i {
    _mm512_set1_epi64(x as i64)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn round<const PRUNE_ROW0: bool>(a: &mut [__m512i; 25], rc: u64) {
    let c0 = _mm512_ternarylogic_epi64::<0x96>(
        _mm512_xor_si512(a[0], a[5]),
        _mm512_xor_si512(a[10], a[15]),
        a[20],
    );
    let c1 = _mm512_ternarylogic_epi64::<0x96>(
        _mm512_xor_si512(a[1], a[6]),
        _mm512_xor_si512(a[11], a[16]),
        a[21],
    );
    let c2 = _mm512_ternarylogic_epi64::<0x96>(
        _mm512_xor_si512(a[2], a[7]),
        _mm512_xor_si512(a[12], a[17]),
        a[22],
    );
    let c3 = _mm512_ternarylogic_epi64::<0x96>(
        _mm512_xor_si512(a[3], a[8]),
        _mm512_xor_si512(a[13], a[18]),
        a[23],
    );
    let c4 = _mm512_ternarylogic_epi64::<0x96>(
        _mm512_xor_si512(a[4], a[9]),
        _mm512_xor_si512(a[14], a[19]),
        a[24],
    );

    let d0 = _mm512_xor_si512(c4, _mm512_rol_epi64::<1>(c1));
    let d1 = _mm512_xor_si512(c0, _mm512_rol_epi64::<1>(c2));
    let d2 = _mm512_xor_si512(c1, _mm512_rol_epi64::<1>(c3));
    let d3 = _mm512_xor_si512(c2, _mm512_rol_epi64::<1>(c4));
    let d4 = _mm512_xor_si512(c3, _mm512_rol_epi64::<1>(c0));

    let b0 = _mm512_xor_si512(a[0], d0);
    let b1 = _mm512_rol_epi64::<44>(_mm512_xor_si512(a[6], d1));
    let b2 = _mm512_rol_epi64::<43>(_mm512_xor_si512(a[12], d2));
    let b3 = _mm512_rol_epi64::<21>(_mm512_xor_si512(a[18], d3));
    let b4 = _mm512_rol_epi64::<14>(_mm512_xor_si512(a[24], d4));
    let e0 = _mm512_xor_si512(_mm512_ternarylogic_epi64::<0xd2>(b0, b1, b2), splat(rc));
    let e1 = _mm512_ternarylogic_epi64::<0xd2>(b1, b2, b3);
    let e2 = _mm512_ternarylogic_epi64::<0xd2>(b2, b3, b4);
    let e3 = _mm512_ternarylogic_epi64::<0xd2>(b3, b4, b0);

    if PRUNE_ROW0 {
        a[0] = e0;
        a[1] = e1;
        a[2] = e2;
        a[3] = e3;
        return;
    }

    let e4 = _mm512_ternarylogic_epi64::<0xd2>(b4, b0, b1);

    let b5 = _mm512_rol_epi64::<28>(_mm512_xor_si512(a[3], d3));
    let b6 = _mm512_rol_epi64::<20>(_mm512_xor_si512(a[9], d4));
    let b7 = _mm512_rol_epi64::<3>(_mm512_xor_si512(a[10], d0));
    let b8 = _mm512_rol_epi64::<45>(_mm512_xor_si512(a[16], d1));
    let b9 = _mm512_rol_epi64::<61>(_mm512_xor_si512(a[22], d2));
    let e5 = _mm512_ternarylogic_epi64::<0xd2>(b5, b6, b7);
    let e6 = _mm512_ternarylogic_epi64::<0xd2>(b6, b7, b8);
    let e7 = _mm512_ternarylogic_epi64::<0xd2>(b7, b8, b9);
    let e8 = _mm512_ternarylogic_epi64::<0xd2>(b8, b9, b5);
    let e9 = _mm512_ternarylogic_epi64::<0xd2>(b9, b5, b6);

    let b10 = _mm512_rol_epi64::<1>(_mm512_xor_si512(a[1], d1));
    let b11 = _mm512_rol_epi64::<6>(_mm512_xor_si512(a[7], d2));
    let b12 = _mm512_rol_epi64::<25>(_mm512_xor_si512(a[13], d3));
    let b13 = _mm512_rol_epi64::<8>(_mm512_xor_si512(a[19], d4));
    let b14 = _mm512_rol_epi64::<18>(_mm512_xor_si512(a[20], d0));
    let e10 = _mm512_ternarylogic_epi64::<0xd2>(b10, b11, b12);
    let e11 = _mm512_ternarylogic_epi64::<0xd2>(b11, b12, b13);
    let e12 = _mm512_ternarylogic_epi64::<0xd2>(b12, b13, b14);
    let e13 = _mm512_ternarylogic_epi64::<0xd2>(b13, b14, b10);
    let e14 = _mm512_ternarylogic_epi64::<0xd2>(b14, b10, b11);

    let b15 = _mm512_rol_epi64::<27>(_mm512_xor_si512(a[4], d4));
    let b16 = _mm512_rol_epi64::<36>(_mm512_xor_si512(a[5], d0));
    let b17 = _mm512_rol_epi64::<10>(_mm512_xor_si512(a[11], d1));
    let b18 = _mm512_rol_epi64::<15>(_mm512_xor_si512(a[17], d2));
    let b19 = _mm512_rol_epi64::<56>(_mm512_xor_si512(a[23], d3));
    let e15 = _mm512_ternarylogic_epi64::<0xd2>(b15, b16, b17);
    let e16 = _mm512_ternarylogic_epi64::<0xd2>(b16, b17, b18);
    let e17 = _mm512_ternarylogic_epi64::<0xd2>(b17, b18, b19);
    let e18 = _mm512_ternarylogic_epi64::<0xd2>(b18, b19, b15);
    let e19 = _mm512_ternarylogic_epi64::<0xd2>(b19, b15, b16);

    let b20 = _mm512_rol_epi64::<62>(_mm512_xor_si512(a[2], d2));
    let b21 = _mm512_rol_epi64::<55>(_mm512_xor_si512(a[8], d3));
    let b22 = _mm512_rol_epi64::<39>(_mm512_xor_si512(a[14], d4));
    let b23 = _mm512_rol_epi64::<41>(_mm512_xor_si512(a[15], d0));
    let b24 = _mm512_rol_epi64::<2>(_mm512_xor_si512(a[21], d1));
    let e20 = _mm512_ternarylogic_epi64::<0xd2>(b20, b21, b22);
    let e21 = _mm512_ternarylogic_epi64::<0xd2>(b21, b22, b23);
    let e22 = _mm512_ternarylogic_epi64::<0xd2>(b22, b23, b24);
    let e23 = _mm512_ternarylogic_epi64::<0xd2>(b23, b24, b20);
    let e24 = _mm512_ternarylogic_epi64::<0xd2>(b24, b20, b21);

    *a = [
        e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, e16, e17, e18, e19,
        e20, e21, e22, e23, e24,
    ];
}

/// Sparse Round 0 + rounds 1..22 + pruned Round 23 for 8-way Keccak-256 of 32-byte inputs.
/// Uses unnormalized lane order `[0, 2, 1, 3, 4, 6, 5, 7]` to eliminate `vpermutexvar` shuffles.
#[target_feature(enable = "avx512f,avx512vl,avx512bw")]
pub unsafe fn keccak256_32b_x8_avx512(ptrs: [*const u8; 8]) -> [[u8; 32]; 8] {
    let r0 = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_loadu_si256(ptrs[0].cast())),
        _mm256_loadu_si256(ptrs[1].cast()),
    );
    let r1 = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_loadu_si256(ptrs[2].cast())),
        _mm256_loadu_si256(ptrs[3].cast()),
    );
    let r2 = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_loadu_si256(ptrs[4].cast())),
        _mm256_loadu_si256(ptrs[5].cast()),
    );
    let r3 = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_loadu_si256(ptrs[6].cast())),
        _mm256_loadu_si256(ptrs[7].cast()),
    );

    let u0 = _mm512_unpacklo_epi64(r0, r1);
    let u1 = _mm512_unpackhi_epi64(r0, r1);
    let u2 = _mm512_unpacklo_epi64(r2, r3);
    let u3 = _mm512_unpackhi_epi64(r2, r3);
    let a0 = _mm512_shuffle_i64x2::<0x88>(u0, u2);
    let a1 = _mm512_shuffle_i64x2::<0x88>(u1, u3);
    let a2 = _mm512_shuffle_i64x2::<0xdd>(u0, u2);
    let a3 = _mm512_shuffle_i64x2::<0xdd>(u1, u3);

    let a4 = splat(0x01);
    let msb = splat(0x8000_0000_0000_0000);

    let c0 = a0;
    let c1 = _mm512_xor_si512(a1, msb);
    let c2 = a2;
    let c3 = a3;
    let c4 = a4;

    let d0 = _mm512_xor_si512(c4, _mm512_rol_epi64::<1>(c1));
    let d1 = _mm512_xor_si512(c0, _mm512_rol_epi64::<1>(c2));
    let d2 = _mm512_xor_si512(c1, _mm512_rol_epi64::<1>(c3));
    let d3 = _mm512_xor_si512(c2, splat(2));
    let d4 = _mm512_xor_si512(c3, _mm512_rol_epi64::<1>(c0));

    let b0 = _mm512_xor_si512(a0, d0);
    let b1 = _mm512_rol_epi64::<44>(d1);
    let b2 = _mm512_rol_epi64::<43>(d2);
    let b3 = _mm512_rol_epi64::<21>(d3);
    let b4 = _mm512_rol_epi64::<14>(d4);

    let b5 = _mm512_rol_epi64::<28>(_mm512_xor_si512(a3, d3));
    let b6 = _mm512_rol_epi64::<20>(d4);
    let b7 = _mm512_rol_epi64::<3>(d0);
    let b8 = _mm512_rol_epi64::<45>(_mm512_xor_si512(msb, d1));
    let b9 = _mm512_rol_epi64::<61>(d2);

    let b10 = _mm512_rol_epi64::<1>(_mm512_xor_si512(a1, d1));
    let b11 = _mm512_rol_epi64::<6>(d2);
    let b12 = _mm512_rol_epi64::<25>(d3);
    let b13 = _mm512_rol_epi64::<8>(d4);
    let b14 = _mm512_rol_epi64::<18>(d0);

    let b15 = _mm512_rol_epi64::<27>(_mm512_xor_si512(a4, d4));
    let b16 = _mm512_rol_epi64::<36>(d0);
    let b17 = _mm512_rol_epi64::<10>(d1);
    let b18 = _mm512_rol_epi64::<15>(d2);
    let b19 = _mm512_rol_epi64::<56>(d3);

    let b20 = _mm512_rol_epi64::<62>(_mm512_xor_si512(a2, d2));
    let b21 = _mm512_rol_epi64::<55>(d3);
    let b22 = _mm512_rol_epi64::<39>(d4);
    let b23 = _mm512_rol_epi64::<41>(d0);
    let b24 = _mm512_rol_epi64::<2>(d1);

    let mut state = [
        _mm512_xor_si512(_mm512_ternarylogic_epi64::<0xd2>(b0, b1, b2), splat(RC[0])),
        _mm512_ternarylogic_epi64::<0xd2>(b1, b2, b3),
        _mm512_ternarylogic_epi64::<0xd2>(b2, b3, b4),
        _mm512_ternarylogic_epi64::<0xd2>(b3, b4, b0),
        _mm512_ternarylogic_epi64::<0xd2>(b4, b0, b1),
        _mm512_ternarylogic_epi64::<0xd2>(b5, b6, b7),
        _mm512_ternarylogic_epi64::<0xd2>(b6, b7, b8),
        _mm512_ternarylogic_epi64::<0xd2>(b7, b8, b9),
        _mm512_ternarylogic_epi64::<0xd2>(b8, b9, b5),
        _mm512_ternarylogic_epi64::<0xd2>(b9, b5, b6),
        _mm512_ternarylogic_epi64::<0xd2>(b10, b11, b12),
        _mm512_ternarylogic_epi64::<0xd2>(b11, b12, b13),
        _mm512_ternarylogic_epi64::<0xd2>(b12, b13, b14),
        _mm512_ternarylogic_epi64::<0xd2>(b13, b14, b10),
        _mm512_ternarylogic_epi64::<0xd2>(b14, b10, b11),
        _mm512_ternarylogic_epi64::<0xd2>(b15, b16, b17),
        _mm512_ternarylogic_epi64::<0xd2>(b16, b17, b18),
        _mm512_ternarylogic_epi64::<0xd2>(b17, b18, b19),
        _mm512_ternarylogic_epi64::<0xd2>(b18, b19, b15),
        _mm512_ternarylogic_epi64::<0xd2>(b19, b15, b16),
        _mm512_ternarylogic_epi64::<0xd2>(b20, b21, b22),
        _mm512_ternarylogic_epi64::<0xd2>(b21, b22, b23),
        _mm512_ternarylogic_epi64::<0xd2>(b22, b23, b24),
        _mm512_ternarylogic_epi64::<0xd2>(b23, b24, b20),
        _mm512_ternarylogic_epi64::<0xd2>(b24, b20, b21),
    ];

    for &rc in &RC[1..23] {
        round::<false>(&mut state, rc);
    }
    round::<true>(&mut state, RC[23]);

    let t0 = _mm512_unpacklo_epi64(state[0], state[1]);
    let t1 = _mm512_unpackhi_epi64(state[0], state[1]);
    let t2 = _mm512_unpacklo_epi64(state[2], state[3]);
    let t3 = _mm512_unpackhi_epi64(state[2], state[3]);
    let q0 = _mm512_shuffle_i64x2::<0x44>(t0, t2);
    let q1 = _mm512_shuffle_i64x2::<0x44>(t1, t3);
    let q2 = _mm512_shuffle_i64x2::<0xee>(t0, t2);
    let q3 = _mm512_shuffle_i64x2::<0xee>(t1, t3);
    let v01 = _mm512_shuffle_i64x2::<0xd8>(q0, q0);
    let v23 = _mm512_shuffle_i64x2::<0xd8>(q1, q1);
    let v45 = _mm512_shuffle_i64x2::<0xd8>(q2, q2);
    let v67 = _mm512_shuffle_i64x2::<0xd8>(q3, q3);

    let mut out = [[0u8; 32]; 8];
    let bp = out.as_mut_ptr().cast::<u8>();
    _mm512_storeu_si512(bp.cast(), v01);
    _mm512_storeu_si512(bp.add(64).cast(), v23);
    _mm512_storeu_si512(bp.add(128).cast(), v45);
    _mm512_storeu_si512(bp.add(192).cast(), v67);
    out
}

/// General 8-way AVX-512 Keccak-256 supporting heterogeneous input lengths.
#[target_feature(enable = "avx512f,avx512vl,avx512bw")]
pub unsafe fn keccak256_x8_avx512(inputs: &[&[u8]; 8]) -> [[u8; 32]; 8] {
    // Fast path when all 8 inputs are 32 bytes.
    if inputs.iter().all(|s| s.len() == 32) {
        let ptrs = core::array::from_fn(|i| inputs[i].as_ptr());
        return keccak256_32b_x8_avx512(ptrs);
    }

    let mut state = [_mm512_setzero_si512(); 25];
    let mut done = [false; 8];
    let mut out = [[0u8; 32]; 8];
    let mut off = 0usize;

    let mut blocks = [[0u8; KECCAK256_RATE]; 8];
    loop {
        let mut any_active = false;
        let mut finish_mask = 0u8;
        for lane in 0..8 {
            if done[lane] {
                continue;
            }
            any_active = true;
            let src = inputs[lane];
            let rem = src.len().saturating_sub(off);
            if rem >= KECCAK256_RATE {
                ptr::copy_nonoverlapping(
                    src.as_ptr().add(off),
                    blocks[lane].as_mut_ptr(),
                    KECCAK256_RATE,
                );
            } else {
                blocks[lane].fill(0);
                if rem > 0 {
                    ptr::copy_nonoverlapping(src.as_ptr().add(off), blocks[lane].as_mut_ptr(), rem);
                }
                blocks[lane][rem] ^= KECCAK_PAD;
                blocks[lane][KECCAK256_RATE - 1] ^= 0x80;
                finish_mask |= 1 << lane;
            }
        }
        if !any_active {
            break;
        }

        // Absorb 17 rate words across all 8 lanes.
        for w in 0..17 {
            let mut words = [0u64; 8];
            for lane in 0..8 {
                if !done[lane] {
                    words[lane] =
                        ptr::read_unaligned(blocks[lane].as_ptr().add(w * 8).cast::<u64>());
                }
            }
            let v: __m512i = transmute(words);
            state[w] = _mm512_xor_si512(state[w], v);
        }

        let all_finishing = (0..8).all(|l| done[l] || ((finish_mask >> l) & 1) != 0);
        if all_finishing {
            for &rc in &RC[..23] {
                round::<false>(&mut state, rc);
            }
            round::<true>(&mut state, RC[23]);
        } else {
            for &rc in &RC {
                round::<false>(&mut state, rc);
            }
        }

        if finish_mask != 0 {
            let s0: [u64; 8] = transmute(state[0]);
            let s1: [u64; 8] = transmute(state[1]);
            let s2: [u64; 8] = transmute(state[2]);
            let s3: [u64; 8] = transmute(state[3]);
            for lane in 0..8 {
                if ((finish_mask >> lane) & 1) != 0 {
                    let dst = out[lane].as_mut_ptr();
                    ptr::write_unaligned(dst.cast::<u64>(), s0[lane]);
                    ptr::write_unaligned(dst.add(8).cast::<u64>(), s1[lane]);
                    ptr::write_unaligned(dst.add(16).cast::<u64>(), s2[lane]);
                    ptr::write_unaligned(dst.add(24).cast::<u64>(), s3[lane]);
                    done[lane] = true;
                }
            }
        }
        if all_finishing {
            break;
        }
        off += KECCAK256_RATE;
    }

    out
}

/// Eight-way AVX-512 Keccak-256 specialized for 64-byte uncompressed secp256k1 public keys,
/// returning the 20-byte Ethereum addresses directly.
#[target_feature(enable = "avx512f,avx512vl")]
pub unsafe fn keccak256_64_x8_addresses_avx512(pubkeys: &[[u8; 64]; 8]) -> [[u8; 20]; 8] {
    let mut a = [_mm512_setzero_si512(); 25];
    for w in 0..8 {
        let mut lane_words = [0u64; 8];
        for lane in 0..8 {
            lane_words[lane] =
                ptr::read_unaligned(pubkeys[lane].as_ptr().add(w * 8).cast::<u64>());
        }
        a[w] = transmute(lane_words);
    }
    a[8] = splat(0x01);
    a[16] = splat(0x8000_0000_0000_0000);

    for &rc in &RC[..23] {
        round::<false>(&mut a, rc);
    }
    round::<true>(&mut a, RC[23]);

    let s1: [u64; 8] = transmute(a[1]);
    let s2: [u64; 8] = transmute(a[2]);
    let s3: [u64; 8] = transmute(a[3]);

    let mut out = [[0u8; 20]; 8];
    for lane in 0..8 {
        let w1 = s1[lane].to_le_bytes();
        let w2 = s2[lane].to_le_bytes();
        let w3 = s3[lane].to_le_bytes();
        out[lane][0..4].copy_from_slice(&w1[4..8]);
        out[lane][4..12].copy_from_slice(&w2);
        out[lane][12..20].copy_from_slice(&w3);
    }
    out
}
