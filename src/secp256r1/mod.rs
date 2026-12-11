//! Variable-time high-throughput NIST P-256 (`secp256r1` / `P256VERIFY` / RIP-7212 / EIP-7951)
//! ECDSA verification with single-call BMI2+ADX and 16-way AVX-512 IFMA runtime dispatch.
//!
//! # Security Warning
//!
//! All routines in this module are **variable-time** and designed solely for **public inputs**
//! (ECDSA verification, RIP-7212 / EIP-7951 `P256VERIFY` precompile, WebAuthn / passkey
//! signature verification). Never pass secret keys or private nonces.

pub(crate) mod ecmul;
pub(crate) mod field;
#[cfg(target_arch = "x86_64")]
pub(crate) mod ifma_16x;
pub(crate) mod scalar;
pub(crate) mod table;

/// Verify a single NIST P-256 ECDSA signature over a 32-byte prehashed message.
///
/// - `msg_hash`: 32-byte message hash (reduced modulo `n` if `>= n`)
/// - `sig`: 64-byte compact big-endian `r || s` (`1 <= r, s < n`; high-`s` accepted per EIP-7951)
/// - `pubkey`: 64-byte uncompressed big-endian `qx || qy` (`0 <= qx, qy < p`, verified on-curve)
#[inline]
pub fn verify(msg_hash: &[u8; 32], sig: &[u8; 64], pubkey: &[u8; 64]) -> bool {
    ecmul::verify_ecdsa(msg_hash, sig, pubkey)
}

/// Direct RIP-7212 / EIP-7951 `P256VERIFY` precompile (`0x0100`) semantics.
///
/// Expects exact 160-byte input `msg_hash (32) || r (32) || s (32) || qx (32) || qy (32)`.
/// Returns `true` if valid (precompile outputs 32-byte big-endian `1`), `false` otherwise
/// (precompile outputs empty bytes).
#[inline]
pub fn p256verify_precompile(input: &[u8]) -> bool {
    if input.len() != 160 {
        return false;
    }
    let msg_hash: &[u8; 32] = input[0..32].try_into().unwrap();
    let sig: &[u8; 64] = input[32..96].try_into().unwrap();
    let pubkey: &[u8; 64] = input[96..160].try_into().unwrap();
    verify(msg_hash, sig, pubkey)
}

/// Verify a fixed batch of 16 NIST P-256 ECDSA signatures.
///
/// Dispatches to the 16-way (`2x8` interleaved) AVX-512 IFMA backend at runtime on x86-64 CPUs
/// supporting `avx512f + avx512ifma + avx512vl + avx512bw + avx512dq`, falling back cleanly to
/// single-call verification on other CPUs.
#[inline]
pub fn verify_batch_16(
    msgs: &[[u8; 32]; 16],
    sigs: &[[u8; 64]; 16],
    pubkeys: &[[u8; 64]; 16],
) -> [bool; 16] {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::secp256k1::has_avx512_ifma() {
            return unsafe { ifma_16x::verify_batch_16_ifma(msgs, sigs, pubkeys) };
        }
    }
    let mut out = [false; 16];
    for i in 0..16 {
        out[i] = verify(&msgs[i], &sigs[i], &pubkeys[i]);
    }
    out
}

/// Verify an arbitrary-length slice of NIST P-256 ECDSA signatures.
///
/// Uses 16-way AVX-512 IFMA for full 16-signature chunks (and padded tails of `>= 4` signatures
/// on AVX-512 IFMA CPUs), and single-call BMI2+ADX for smaller remainders.
pub fn verify_batch(
    msgs: &[[u8; 32]],
    sigs: &[[u8; 64]],
    pubkeys: &[[u8; 64]],
    out: &mut [bool],
) {
    let n = msgs.len();
    assert_eq!(sigs.len(), n);
    assert_eq!(pubkeys.len(), n);
    assert_eq!(out.len(), n);

    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    if crate::secp256k1::has_avx512_ifma() {
        while i + 16 <= n {
            let m: &[[u8; 32]; 16] = msgs[i..i + 16].try_into().unwrap();
            let s: &[[u8; 64]; 16] = sigs[i..i + 16].try_into().unwrap();
            let p: &[[u8; 64]; 16] = pubkeys[i..i + 16].try_into().unwrap();
            let res = unsafe { ifma_16x::verify_batch_16_ifma(m, s, p) };
            out[i..i + 16].copy_from_slice(&res);
            i += 16;
        }
        let rem = n - i;
        if rem >= 4 {
            let mut m = [msgs[i]; 16];
            let mut s = [sigs[i]; 16];
            let mut p = [pubkeys[i]; 16];
            m[..rem].copy_from_slice(&msgs[i..n]);
            s[..rem].copy_from_slice(&sigs[i..n]);
            p[..rem].copy_from_slice(&pubkeys[i..n]);
            let res = unsafe { ifma_16x::verify_batch_16_ifma(&m, &s, &p) };
            out[i..n].copy_from_slice(&res[..rem]);
            return;
        }
    }
    while i < n {
        out[i] = verify(&msgs[i], &sigs[i], &pubkeys[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use p256::ecdsa::{signature::hazmat::PrehashSigner, Signature, SigningKey};
    use p256::elliptic_curve::sec1::ToEncodedPoint;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    fn make_valid_sample(rng: &mut StdRng) -> ([u8; 32], [u8; 64], [u8; 64]) {
        let sk = SigningKey::random(rng);
        let vk = sk.verifying_key();
        let pt = vk.to_encoded_point(false);
        let mut pubkey = [0u8; 64];
        pubkey.copy_from_slice(&pt.as_bytes()[1..65]);
        let mut msg = [0u8; 32];
        rng.fill(&mut msg);
        let sig: Signature = sk.sign_prehash(&msg).unwrap();
        let mut sig64 = [0u8; 64];
        sig64.copy_from_slice(&sig.to_bytes());
        (msg, sig64, pubkey)
    }

    #[test]
    fn p256_field_and_scalar_basic() {
        use field::Fe;
        use scalar::Scalar;
        let mut rng = StdRng::seed_from_u64(0x5255_5231);
        for _ in 0..200 {
            let mut b1 = [0u8; 32];
            let mut b2 = [0u8; 32];
            rng.fill(&mut b1);
            rng.fill(&mut b2);
            b1[0] &= 0x7F;
            b2[0] &= 0x7F;
            let a = Fe::from_be_bytes(&b1).unwrap();
            let b = Fe::from_be_bytes(&b2).unwrap();
            assert_eq!(a.mul(a.invert()), Fe::ONE);
            assert_eq!(a.add(b).sub(b), a);
            assert_eq!(a.mul(b), b.mul(a));

            let s1 = Scalar::from_be_bytes_nonzero(&b1).unwrap();
            assert_eq!(s1.mul(s1.invert()), Scalar::ONE);
        }
    }

    #[test]
    fn differential_p256_single_and_batch_vs_p256_and_awslc() {
        let mut rng = StdRng::seed_from_u64(0x9A56_2561);
        let n = 512usize;
        let mut msgs = Vec::with_capacity(n);
        let mut sigs = Vec::with_capacity(n);
        let mut pubs = Vec::with_capacity(n);
        let mut expected = Vec::with_capacity(n);

        for i in 0..n {
            let (mut msg, mut sig, mut pk) = make_valid_sample(&mut rng);
            let mut is_valid = true;
            if i % 7 == 0 {
                // Flip a bit in msg -> invalid
                msg[0] ^= 1;
                is_valid = false;
            } else if i % 11 == 0 {
                // High-s malleation: s' = n - s -> STILL VALID per EIP-7951!
                let s_orig = scalar::Scalar::from_be_bytes_nonzero(sig[32..64].try_into().unwrap())
                    .unwrap();
                let mut neg_s = [0u64; 4];
                let mut borrow = 0u64;
                for k in 0..4 {
                    let (d, b1) = scalar::N[k].overflowing_sub(s_orig.0[k]);
                    let (d, b2) = d.overflowing_sub(borrow);
                    neg_s[k] = d;
                    borrow = (b1 || b2) as u64;
                }
                for k in 0..4 {
                    sig[32 + (3 - k) * 8..32 + (4 - k) * 8].copy_from_slice(&neg_s[k].to_be_bytes());
                }
                is_valid = true;
            } else if i % 13 == 0 {
                // Perturb pubkey off-curve -> invalid
                pk[63] ^= 1;
                is_valid = false;
            }
            msgs.push(msg);
            sigs.push(sig);
            pubs.push(pk);
            expected.push(is_valid);

            // Check single-call & precompile ABI
            assert_eq!(verify(&msg, &sig, &pk), is_valid, "1-way mismatch at {i}");
            let mut inp = [0u8; 160];
            inp[0..32].copy_from_slice(&msg);
            inp[32..96].copy_from_slice(&sig);
            inp[96..160].copy_from_slice(&pk);
            assert_eq!(p256verify_precompile(&inp), is_valid);
        }

        // Check verify_batch across the full 512 mixed valid/high-s/invalid set
        let mut batch_out = vec![false; n];
        verify_batch(&msgs, &sigs, &pubs, &mut batch_out);
        assert_eq!(batch_out, expected);

        // Also cross-check valid non-malleated samples against aws-lc-rs & ring
        for i in 0..16 {
            let (msg, sig, pk) = make_valid_sample(&mut rng);
            assert!(verify(&msg, &sig, &pk));
            let mut sec1 = [0u8; 65];
            sec1[0] = 0x04;
            sec1[1..65].copy_from_slice(&pk);
            // aws-lc-rs UnparsedPublicKey verifies message (hashes with SHA-256 internally),
            // whereas prehashed digest matches directly when we sign SHA-256(raw)!
            let raw = [i as u8; 40];
            let digest = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, &raw);
            let sk = SigningKey::random(&mut rng);
            let pt = sk.verifying_key().to_encoded_point(false);
            let mut pk2 = [0u8; 64];
            pk2.copy_from_slice(&pt.as_bytes()[1..65]);
            let s2: Signature = sk.sign_prehash(digest.as_ref()).unwrap();
            let mut s64 = [0u8; 64];
            s64.copy_from_slice(&s2.to_bytes());
            let awslc_ok = aws_lc_rs::signature::UnparsedPublicKey::new(
                &aws_lc_rs::signature::ECDSA_P256_SHA256_FIXED,
                pt.as_bytes(),
            )
            .verify(&raw, &s64)
            .is_ok();
            let ring_ok = ring::signature::UnparsedPublicKey::new(
                &ring::signature::ECDSA_P256_SHA256_FIXED,
                pt.as_bytes(),
            )
            .verify(&raw, &s64)
            .is_ok();
            assert!(awslc_ok && ring_ok);
            assert!(verify(digest.as_ref().try_into().unwrap(), &s64, &pk2));
        }
    }

    #[test]
    fn p256_edge_cases_single_and_batch() {
        let mut rng = StdRng::seed_from_u64(0xE179_5100);
        let (vm, vs, vp) = make_valid_sample(&mut rng);

        // Wrong precompile lengths
        assert!(!p256verify_precompile(&[]));
        assert!(!p256verify_precompile(&[0u8; 159]));
        assert!(!p256verify_precompile(&[0u8; 161]));

        let n_be: [u8; 32] = [
            0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            0xFF, 0xFF, 0xBC, 0xE6, 0xFA, 0xAD, 0xA7, 0x17, 0x9E, 0x84, 0xF3, 0xB9, 0xCA, 0xC2,
            0xFC, 0x63, 0x25, 0x51,
        ];
        let p_be: [u8; 32] = [
            0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            0xFF, 0xFF, 0xFF, 0xFF,
        ];
        let gx_be: [u8; 32] = [
            0x6B, 0x17, 0xD1, 0xF2, 0xE1, 0x2C, 0x42, 0x47, 0xF8, 0xBC, 0xE6, 0xE5, 0x63, 0xA4,
            0x40, 0xF2, 0x77, 0x03, 0x7D, 0x81, 0x2D, 0xEB, 0x33, 0xA0, 0xF4, 0xA1, 0x39, 0x45,
            0xD8, 0x98, 0xC2, 0x96,
        ];
        let gy_be: [u8; 32] = [
            0x4F, 0xE3, 0x42, 0xE2, 0xFE, 0x1A, 0x7F, 0x9B, 0x8E, 0xE7, 0xEB, 0x4A, 0x7C, 0x0F,
            0x9E, 0x16, 0x2B, 0xCE, 0x33, 0x57, 0x6B, 0x31, 0x5E, 0xCE, 0xCB, 0xB6, 0x40, 0x68,
            0x37, 0xBF, 0x51, 0xF5,
        ];

        let mut cases: Vec<([u8; 32], [u8; 64], [u8; 64], bool)> = Vec::new();
        cases.push((vm, vs, vp, true));
        // r == 0, s == 0, r == n, s == n, r == 0xFF..FF, s == 0xFF..FF
        let mut bad = vs;
        bad[0..32].fill(0);
        cases.push((vm, bad, vp, false));
        let mut bad = vs;
        bad[32..64].fill(0);
        cases.push((vm, bad, vp, false));
        let mut bad = vs;
        bad[0..32].copy_from_slice(&n_be);
        cases.push((vm, bad, vp, false));
        let mut bad = vs;
        bad[32..64].copy_from_slice(&n_be);
        cases.push((vm, bad, vp, false));
        cases.push((vm, [0xFF; 64], vp, false));
        // Pubkey (0,0), qx == p, qy == p, off-curve
        cases.push((vm, vs, [0u8; 64], false));
        let mut badp = vp;
        badp[0..32].copy_from_slice(&p_be);
        cases.push((vm, vs, badp, false));
        let mut badp = vp;
        badp[32..64].copy_from_slice(&p_be);
        cases.push((vm, vs, badp, false));
        let mut badp = vp;
        badp[63] ^= 1;
        cases.push((vm, vs, badp, false));

        // Crafted Q = G, u1 = 1, u2 = 1 -> R = 2G (triggers H == 0 doubling collision inside EC loop!)
        // Choose r = (2G).x, s = r (so u2 = r/s = 1), h = r (so u1 = h/s = 1) -> R = G + G = 2G!
        // Compute (2G).x via p256:
        let two_g = (p256::ProjectivePoint::GENERATOR + p256::ProjectivePoint::GENERATOR).to_affine();
        let two_g_pt = two_g.to_encoded_point(false);
        let r_2g: [u8; 32] = two_g_pt.as_bytes()[1..33].try_into().unwrap();
        let mut sig_2g = [0u8; 64];
        sig_2g[0..32].copy_from_slice(&r_2g);
        sig_2g[32..64].copy_from_slice(&r_2g);
        let mut pk_g = [0u8; 64];
        pk_g[0..32].copy_from_slice(&gx_be);
        pk_g[32..64].copy_from_slice(&gy_be);
        cases.push((r_2g, sig_2g, pk_g, true));

        // Crafted Q = -G, u1 = 1, u2 = 1 -> R = G + (-G) = O (point at infinity -> must return false!)
        let neg_g = (-p256::ProjectivePoint::GENERATOR).to_affine().to_encoded_point(false);
        let mut pk_neg_g = [0u8; 64];
        pk_neg_g.copy_from_slice(&neg_g.as_bytes()[1..65]);
        cases.push((r_2g, sig_2g, pk_neg_g, false));

        // Message hash >= n (h = 0xFF..FF, valid signature for h mod n!)
        let mut h_ge_n = [0xFFu8; 32];
        h_ge_n[0] = 0xFF;
        let sk = SigningKey::random(&mut rng);
        let pt = sk.verifying_key().to_encoded_point(false);
        let mut pk_h = [0u8; 64];
        pk_h.copy_from_slice(&pt.as_bytes()[1..65]);
        let sig_h: Signature = sk.sign_prehash(&h_ge_n).unwrap();
        let mut sig_h64 = [0u8; 64];
        sig_h64.copy_from_slice(&sig_h.to_bytes());
        cases.push((h_ge_n, sig_h64, pk_h, true));

        // Pad up to 33 cases so verify_batch exercises 0..=33 lengths
        while cases.len() < 33 {
            let (m, s, p) = make_valid_sample(&mut rng);
            cases.push((m, s, p, true));
        }

        let msgs: Vec<[u8; 32]> = cases.iter().map(|c| c.0).collect();
        let sigs: Vec<[u8; 64]> = cases.iter().map(|c| c.1).collect();
        let pubs: Vec<[u8; 64]> = cases.iter().map(|c| c.2).collect();
        let exp: Vec<bool> = cases.iter().map(|c| c.3).collect();

        for i in 0..cases.len() {
            assert_eq!(verify(&msgs[i], &sigs[i], &pubs[i]), exp[i], "1-way edge {i}");
        }
        for len in [0usize, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33] {
            let mut out = vec![false; len];
            verify_batch(&msgs[..len], &sigs[..len], &pubs[..len], &mut out);
            assert_eq!(&out[..], &exp[..len], "batch len={len} edge mismatch");
        }
    }
}
