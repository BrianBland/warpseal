//! Variable-time high-throughput secp256k1 `ecrecover` (single-call BMI2+ADX and
//! 8-way / 16-way AVX-512 IFMA batched recovery) with runtime CPU dispatch.
//!
//! # Security Warning
//!
//! All routines in this module are **variable-time** and designed solely for **public inputs**
//! (ECDSA signature recovery / verification, EVM `ECRECOVER` precompile `0x01`, transaction
//! sender recovery, EIP-7702 authority recovery). Never pass secret keys or private nonces.

pub(crate) mod ecmul;
pub(crate) mod field;
#[cfg(target_arch = "x86_64")]
pub(crate) mod ifma_16x;
#[cfg(target_arch = "x86_64")]
pub(crate) mod ifma_8x;
pub(crate) use crate::safegcd;
pub(crate) mod scalar;
pub(crate) mod table;

use ecmul::{ecrecover_address as ecmul_recover_address, recover_point};

/// Recover the 20-byte Ethereum address from `(msg_hash, r, s, recid)`.
///
/// `recid` must be in `0..=3` (EVM precompile `0x01` accepts `v ∈ {27, 28}` → `recid = v - 27`).
/// Returns `None` if `r`, `s`, or `recid` is invalid, `x` is not on the curve, or the recovered
/// point is at infinity.
#[inline]
pub fn ecrecover_address(
    msg_hash: &[u8; 32],
    sig: &[u8; 64],
    recid: u8,
) -> Option<[u8; 20]> {
    ecmul_recover_address(msg_hash, sig, recid)
}

/// Recover the uncompressed 64-byte secp256k1 public key (`X || Y`, big-endian) from
/// `(msg_hash, sig[64] = r || s, recid)`.
#[inline]
pub fn ecrecover_pubkey(
    msg_hash: &[u8; 32],
    sig: &[u8; 64],
    recid: u8,
) -> Option<[u8; 64]> {
    let pt = recover_point(msg_hash, sig, recid)?;
    let mut out = [0u8; 64];
    let mut x = [0u8; 32];
    let mut y = [0u8; 32];
    pt.x.write_be_bytes(&mut x);
    pt.y.write_be_bytes(&mut y);
    out[0..32].copy_from_slice(&x);
    out[32..64].copy_from_slice(&y);
    Some(out)
}

/// EVM precompile `0x01` (`ECRECOVER`) ABI entry point.
///
/// Reads up to 128 bytes (`hash[32] || v[32] || r[32] || s[32]`, right-padded with zeros if
/// shorter). Returns `Some([0u8; 12] || address[20])` on valid recovery (`v ∈ {27, 28}`),
/// or `None` (empty precompile output) on invalid input.
#[inline]
pub fn ecrecover_precompile(input: &[u8]) -> Option<[u8; 32]> {
    let mut buf = [0u8; 128];
    let copy_len = input.len().min(128);
    buf[..copy_len].copy_from_slice(&input[..copy_len]);

    // `v` is a 32-byte big-endian integer that must equal 27 or 28.
    if buf[32..63].iter().any(|&b| b != 0) {
        return None;
    }
    let v = buf[63];
    if v != 27 && v != 28 {
        return None;
    }

    let msg: &[u8; 32] = buf[0..32].try_into().unwrap();
    let sig: &[u8; 64] = buf[64..128].try_into().unwrap();
    let addr = ecrecover_address(msg, sig, v - 27)?;

    let mut out = [0u8; 32];
    out[12..32].copy_from_slice(&addr);
    Some(out)
}

/// Returns whether the current CPU supports the AVX-512 IFMA batch engine.
#[inline]
pub fn has_avx512_ifma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512ifma")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Recover 16 Ethereum addresses in one 2×8 interleaved AVX-512 IFMA batch (with automatic
/// scalar fallback on CPUs without AVX-512 IFMA).
#[inline]
pub fn ecrecover_batch_16(
    msgs: &[[u8; 32]; 16],
    sigs: &[[u8; 64]; 16],
    recids: &[u8; 16],
) -> [Option<[u8; 20]>; 16] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_ifma() {
            return unsafe { ifma_16x::ecrecover_address_batch16(msgs, sigs, recids) };
        }
    }
    core::array::from_fn(|i| ecrecover_address(&msgs[i], &sigs[i], recids[i]))
}

/// Recover 8 Ethereum addresses in one 8-way AVX-512 IFMA batch (with automatic scalar fallback
/// on CPUs without AVX-512 IFMA).
#[inline]
pub fn ecrecover_batch_8(
    msgs: &[[u8; 32]; 8],
    sigs: &[[u8; 64]; 8],
    recids: &[u8; 8],
) -> [Option<[u8; 20]>; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_ifma() {
            return unsafe { ifma_8x::ecrecover_address_batch8(msgs, sigs, recids) };
        }
    }
    core::array::from_fn(|i| ecrecover_address(&msgs[i], &sigs[i], recids[i]))
}

/// Recover an arbitrary-length slice of Ethereum addresses from compact 64-byte (`r || s`)
/// signatures.
///
/// Automatically dispatches to 16-way (2×8 interleaved) AVX-512 IFMA for full 16-item chunks,
/// 8-way AVX-512 IFMA for an 8-item tail, and BMI2+ADX single-call recovery for the remainder.
pub fn ecrecover_batch(
    msgs: &[[u8; 32]],
    sigs: &[[u8; 64]],
    recids: &[u8],
    out: &mut [Option<[u8; 20]>],
) {
    let n = msgs.len();
    assert!(
        sigs.len() == n && recids.len() == n && out.len() == n,
        "ecrecover_batch: all slice lengths must match"
    );
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 8 && has_avx512_ifma() {
            while i + 16 <= n {
                let m: &[[u8; 32]; 16] = msgs[i..i + 16].try_into().unwrap();
                let s: &[[u8; 64]; 16] = sigs[i..i + 16].try_into().unwrap();
                let v: &[u8; 16] = recids[i..i + 16].try_into().unwrap();
                let res = unsafe { ifma_16x::ecrecover_address_batch16(m, s, v) };
                out[i..i + 16].copy_from_slice(&res);
                i += 16;
            }
            if i + 8 <= n {
                let m: &[[u8; 32]; 8] = msgs[i..i + 8].try_into().unwrap();
                let s: &[[u8; 64]; 8] = sigs[i..i + 8].try_into().unwrap();
                let v: &[u8; 8] = recids[i..i + 8].try_into().unwrap();
                let res = unsafe { ifma_8x::ecrecover_address_batch8(m, s, v) };
                out[i..i + 8].copy_from_slice(&res);
                i += 8;
            }
        }
    }
    while i < n {
        out[i] = ecrecover_address(&msgs[i], &sigs[i], recids[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::keccak256_64_address;
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use secp256k1::{
        Message, Secp256k1, SecretKey,
        ecdsa::{RecoverableSignature, RecoveryId},
    };

    fn ref_ecrecover(msg: &[u8; 32], r: &[u8; 32], s: &[u8; 32], recid: u8) -> Option<[u8; 20]> {
        let _secp = Secp256k1::verification_only();
        let rid = RecoveryId::try_from(recid as i32).ok()?;
        let mut compact = [0u8; 64];
        compact[..32].copy_from_slice(r);
        compact[32..].copy_from_slice(s);
        let sig = RecoverableSignature::from_compact(&compact, rid).ok()?;
        let pk = sig.recover_ecdsa(Message::from_digest(*msg)).ok()?;
        let uncomp = pk.serialize_uncompressed();
        let pk64: &[u8; 64] = uncomp[1..65].try_into().unwrap();
        Some(keccak256_64_address(pk64))
    }

    #[test]
    fn field_and_safegcd_basic() {
        let a = field::Fe([0x1234_5678_9ABC_DEF1, 0xFEDC_BA98_7654_3210, 42, 0x7FFF_FFFF_FFFF_FFFF]);
        let inv = field::Fe(safegcd::invert_mod_p(a.0));
        assert_eq!(a.mul(inv).normalize(), field::Fe::ONE);

        let sc = scalar::Scalar([123456789, 987654321, 0xCAFE_BABE, 0x1234]);
        let sc_inv = scalar::Scalar(safegcd::invert_mod_n(sc.0));
        assert_eq!(sc.mul(sc_inv), scalar::Scalar::ONE);
    }

    #[test]
    fn differential_single_and_precompile_vs_libsecp256k1() {
        let _secp = Secp256k1::new();
        let mut rng = StdRng::seed_from_u64(0xB45E_C0DE_5EC9_2561);
        for i in 0..2_000usize {
            let mut sk_bytes = [0u8; 32];
            rng.fill(&mut sk_bytes);
            let sk = SecretKey::from_secret_bytes(sk_bytes).unwrap();
            let mut msg_bytes = [0u8; 32];
            rng.fill(&mut msg_bytes);
            let msg = Message::from_digest(msg_bytes);
            let rsig = RecoverableSignature::sign_ecdsa_recoverable(msg, &sk);
            let (rid, compact) = rsig.serialize_compact();
            let recid = rid as u8;
            let r: [u8; 32] = compact[0..32].try_into().unwrap();
            let s: [u8; 32] = compact[32..64].try_into().unwrap();

            let expected = ref_ecrecover(&msg_bytes, &r, &s, recid);
            let got = ecrecover_address(&msg_bytes, &compact, recid);
            assert_eq!(got, expected, "1-way mismatch at iter {i}");

            if recid < 2 {
                let mut input = [0u8; 128];
                input[0..32].copy_from_slice(&msg_bytes);
                input[63] = 27 + recid;
                input[64..96].copy_from_slice(&r);
                input[96..128].copy_from_slice(&s);
                let pre = ecrecover_precompile(&input).unwrap();
                assert_eq!(&pre[12..32], expected.unwrap().as_slice());
            }
        }
    }

    #[test]
    fn differential_batch8_and_batch16_vs_libsecp256k1() {
        let _secp = Secp256k1::new();
        let mut rng = StdRng::seed_from_u64(0x16B4_7C40_5EC9_2561);
        let total = 2_000usize;
        let mut msgs = Vec::with_capacity(total);
        let mut sigs = Vec::with_capacity(total);
        let mut recids = Vec::with_capacity(total);
        let mut expected = Vec::with_capacity(total);

        for i in 0..total {
            let mut sk_bytes = [0u8; 32];
            rng.fill(&mut sk_bytes);
            let sk = SecretKey::from_secret_bytes(sk_bytes).unwrap();
            let mut msg_bytes = [0u8; 32];
            rng.fill(&mut msg_bytes);
            let msg = Message::from_digest(msg_bytes);
            let rsig = RecoverableSignature::sign_ecdsa_recoverable(msg, &sk);
            let (rid, mut compact) = rsig.serialize_compact();
            let mut recid = rid as u8;

            // Inject invalid signatures into every 19th slot.
            if i % 19 == 0 {
                compact[0..32].fill(0);
            } else if i % 23 == 0 {
                compact[32..64].fill(0xFF);
            } else if i % 29 == 0 {
                recid = 4;
            }
            let r: [u8; 32] = compact[0..32].try_into().unwrap();
            let s: [u8; 32] = compact[32..64].try_into().unwrap();
            expected.push(ref_ecrecover(&msg_bytes, &r, &s, recid));
            msgs.push(msg_bytes);
            sigs.push(compact);
            recids.push(recid);
        }

        let mut out = vec![None; total];
        ecrecover_batch(&msgs, &sigs, &recids, &mut out);
        assert_eq!(out, expected);

        // Also explicitly verify batch_8 entry point.
        let got8 = ecrecover_batch_8(
            msgs[0..8].try_into().unwrap(),
            sigs[0..8].try_into().unwrap(),
            recids[0..8].try_into().unwrap(),
        );
        assert_eq!(&got8[..], &expected[0..8]);
    }

    #[test]
    fn comprehensive_edge_cases_single_and_batch() {
        let _secp = Secp256k1::new();
        let mut rng = StdRng::seed_from_u64(0xED6E_CA5E_5EC9_2561);
        let n_be: [u8; 32] = [
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            0xFF, 0xFE, 0xBA, 0xAE, 0xDC, 0xE6, 0xAF, 0x48, 0xA0, 0x3B, 0xBF, 0xD2, 0x5E, 0x8C,
            0xD0, 0x36, 0x41, 0x41,
        ];
        let n_minus_1_be: [u8; 32] = [
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            0xFF, 0xFE, 0xBA, 0xAE, 0xDC, 0xE6, 0xAF, 0x48, 0xA0, 0x3B, 0xBF, 0xD2, 0x5E, 0x8C,
            0xD0, 0x36, 0x41, 0x40,
        ];
        let p_minus_n_be: [u8; 32] = [
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x01, 0x45, 0x51, 0x23, 0x19, 0x50, 0xB7, 0x5F, 0xC4, 0x40, 0x2D, 0xA1, 0x72,
            0x2F, 0xC9, 0xBA, 0xEE,
        ];
        let mut p_minus_n_minus_1_be = p_minus_n_be;
        p_minus_n_minus_1_be[31] -= 1;

        let mut sk_bytes = [0u8; 32];
        rng.fill(&mut sk_bytes);
        let sk = SecretKey::from_secret_bytes(sk_bytes).unwrap();
        let mut valid_msg = [0u8; 32];
        rng.fill(&mut valid_msg);
        let (rid, compact) = RecoverableSignature::sign_ecdsa_recoverable(Message::from_digest(valid_msg), &sk)
            .serialize_compact();
        let valid_r: [u8; 32] = compact[0..32].try_into().unwrap();
        let valid_s: [u8; 32] = compact[32..64].try_into().unwrap();
        let valid_v = rid as u8;

        // Malleated high-s signature (n - s, flipped parity)
        let s_sc = scalar::Scalar::from_be_bytes_canonical(&valid_s).unwrap();
        let neg_s = s_sc.neg();
        let mut high_s = [0u8; 32];
        for i in 0..4 {
            high_s[i * 8..i * 8 + 8].copy_from_slice(&neg_s.0[3 - i].to_be_bytes());
        }

        // Crafted Q = O (point at infinity) and Q = 2G (doubling collision h == 0)
        let gx_be: [u8; 32] = [
            0x79, 0xBE, 0x66, 0x7E, 0xF9, 0xDC, 0xBB, 0xAC, 0x55, 0xA0, 0x62, 0x95, 0xCE, 0x87,
            0x0B, 0x07, 0x02, 0x9B, 0xFC, 0xDB, 0x2D, 0xCE, 0x28, 0xD9, 0x59, 0xF2, 0x81, 0x5B,
            0x16, 0xF8, 0x17, 0x98,
        ];
        let one_be = {
            let mut b = [0u8; 32];
            b[31] = 1;
            b
        };
        let two_be = {
            let mut b = [0u8; 32];
            b[31] = 2;
            b
        };
        let five_be = {
            let mut b = [0u8; 32];
            b[31] = 5; // 5^3 + 7 = 132 is a quadratic non-residue mod p
            b
        };

        let cases: Vec<([u8; 32], [u8; 32], [u8; 32], u8)> = vec![
            (valid_msg, [0u8; 32], valid_s, valid_v),
            (valid_msg, valid_r, [0u8; 32], valid_v),
            (valid_msg, n_be, valid_s, valid_v),
            (valid_msg, valid_r, n_be, valid_v),
            (valid_msg, [0xFFu8; 32], valid_s, valid_v),
            (valid_msg, valid_r, [0xFFu8; 32], valid_v),
            (valid_msg, n_minus_1_be, n_minus_1_be, 0),
            (valid_msg, n_minus_1_be, n_minus_1_be, 1),
            (valid_msg, valid_r, valid_s, 4),
            (valid_msg, valid_r, valid_s, 255),
            (valid_msg, valid_r, high_s, valid_v ^ 1),
            (valid_msg, five_be, valid_s, 0),
            (valid_msg, five_be, valid_s, 1),
            (valid_msg, p_minus_n_be, valid_s, 2),
            (valid_msg, p_minus_n_be, valid_s, 3),
            (valid_msg, p_minus_n_minus_1_be, valid_s, 2),
            (valid_msg, p_minus_n_minus_1_be, valid_s, 3),
            (valid_msg, one_be, one_be, 2),
            (valid_msg, one_be, one_be, 3),
            (valid_msg, two_be, one_be, 2),
            (valid_msg, two_be, one_be, 3),
            (one_be, gx_be, one_be, 0),    // Q = O (infinity)
            (n_minus_1_be, gx_be, one_be, 0), // Q = 2G (doubling collision)
            ([0u8; 32], gx_be, one_be, 0),
            ([0u8; 32], gx_be, one_be, 1),
            ([0xFFu8; 32], valid_r, valid_s, valid_v),
            (valid_msg, valid_r, valid_s, valid_v),
        ];

        let mut msgs = Vec::new();
        let mut sigs = Vec::new();
        let mut recids = Vec::new();
        let mut expected = Vec::new();
        for (i, &(m, r, s, v)) in cases.iter().enumerate() {
            let mut sig = [0u8; 64];
            sig[0..32].copy_from_slice(&r);
            sig[32..64].copy_from_slice(&s);
            let exp = ref_ecrecover(&m, &r, &s, v);
            let got = ecrecover_address(&m, &sig, v);
            assert_eq!(got, exp, "edge case {i} single mismatch");
            msgs.push(m);
            sigs.push(sig);
            recids.push(v);
            expected.push(exp);
        }

        // Pad to 33 items so batch exercises 16 + 16 + 1 and every boundary slice length.
        while msgs.len() < 33 {
            msgs.push(valid_msg);
            sigs.push(compact);
            recids.push(valid_v);
            expected.push(ref_ecrecover(&valid_msg, &valid_r, &valid_s, valid_v));
        }

        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33] {
            let mut out = vec![None; len];
            ecrecover_batch(&msgs[..len], &sigs[..len], &recids[..len], &mut out);
            assert_eq!(out, expected[..len], "ecrecover_batch edge len={len}");
        }

        // All-invalid batch of 16
        let inv_m = [[0u8; 32]; 16];
        let inv_s = [[0u8; 64]; 16];
        let inv_v = [0u8; 16];
        assert_eq!(ecrecover_batch_16(&inv_m, &inv_s, &inv_v), [None; 16]);
    }
}
