//! Variable-time high-throughput Ed25519 signature verification (single-call + 16-way
//! independent AVX-512 IFMA `[bool; 16]`) with runtime CPU dispatch and zero runtime deps.
//!
//! # Security Warning
//!
//! All routines in this module are **variable-time** and designed solely for **public inputs**
//! (Ed25519 signature verification). Never pass secret keys.

pub(crate) mod ecmul;
pub(crate) mod field;
#[cfg(target_arch = "x86_64")]
pub(crate) mod ifma_16x;
pub(crate) mod scalar;
pub(crate) mod sha512;
pub(crate) mod table;

/// Verify a single Ed25519 signature (`[s]B - [k]A == R`, canonical `s < L`, canonical `A` & `R`).
#[inline]
pub fn verify(pubkey: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    ecmul::verify_ed25519(pubkey, msg, sig)
}

/// Verify 16 independent Ed25519 signatures, returning exact per-signature `[bool; 16]`.
///
/// Unlike randomized batch verification (which only returns a single all-or-nothing boolean),
/// every lane is verified independently so an invalid signature never invalidates its neighbors.
#[inline]
pub fn verify_batch_16(
    pubkeys: &[[u8; 32]; 16],
    msgs: &[&[u8]; 16],
    sigs: &[[u8; 64]; 16],
) -> [bool; 16] {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::secp256k1::has_avx512_ifma() {
            return unsafe { ifma_16x::verify_batch_16_ifma(pubkeys, msgs, sigs) };
        }
    }
    let mut out = [false; 16];
    for i in 0..16 {
        out[i] = verify(&pubkeys[i], msgs[i], &sigs[i]);
    }
    out
}

/// Verify an arbitrary-length slice of independent Ed25519 signatures.
pub fn verify_batch(
    pubkeys: &[[u8; 32]],
    msgs: &[&[u8]],
    sigs: &[[u8; 64]],
    out: &mut [bool],
) {
    let n = pubkeys.len();
    assert_eq!(msgs.len(), n);
    assert_eq!(sigs.len(), n);
    assert_eq!(out.len(), n);

    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    if crate::secp256k1::has_avx512_ifma() {
        while i + 16 <= n {
            let p: &[[u8; 32]; 16] = pubkeys[i..i + 16].try_into().unwrap();
            let m: &[&[u8]; 16] = msgs[i..i + 16].try_into().unwrap();
            let s: &[[u8; 64]; 16] = sigs[i..i + 16].try_into().unwrap();
            let res = unsafe { ifma_16x::verify_batch_16_ifma(p, m, s) };
            out[i..i + 16].copy_from_slice(&res);
            i += 16;
        }
        let rem = n - i;
        if rem >= 4 {
            let mut p = [pubkeys[i]; 16];
            let mut m = [msgs[i]; 16];
            let mut s = [sigs[i]; 16];
            p[..rem].copy_from_slice(&pubkeys[i..n]);
            m[..rem].copy_from_slice(&msgs[i..n]);
            s[..rem].copy_from_slice(&sigs[i..n]);
            let res = unsafe { ifma_16x::verify_batch_16_ifma(&p, &m, &s) };
            out[i..n].copy_from_slice(&res[..rem]);
            return;
        }
    }
    while i < n {
        out[i] = verify(&pubkeys[i], msgs[i], &sigs[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::{Signer, SigningKey};
    use rand::{rngs::StdRng, Rng, SeedableRng};

    #[test]
    fn ed25519_differential_vs_dalek_ring_awslc() {
        let mut rng = StdRng::seed_from_u64(0xED25_5190);
        let n = 256usize;
        let mut pubs = Vec::with_capacity(n);
        let mut msg_vecs: Vec<Vec<u8>> = Vec::with_capacity(n);
        let mut sigs = Vec::with_capacity(n);
        let mut expected = Vec::with_capacity(n);

        for i in 0..n {
            let mut seed = [0u8; 32];
            rng.fill(&mut seed);
            let sk = SigningKey::from_bytes(&seed);
            let pk = sk.verifying_key();
            let msg_len = if i < 128 { 32 } else { (i * 13) % 240 };
            let mut msg = vec![0u8; msg_len];
            rng.fill(&mut msg[..]);
            let mut sig_bytes = sk.sign(&msg).to_bytes();
            let mut pk_bytes = pk.to_bytes();
            let mut is_valid = true;

            if i % 9 == 0 {
                // Corrupt signature bit
                sig_bytes[10] ^= 1;
                is_valid = false;
            } else if i % 13 == 0 {
                // Non-canonical s >= L
                sig_bytes[63] |= 0xF0;
                is_valid = false;
            } else if i % 17 == 0 {
                // Non-canonical pubkey y = 2^255 - 1 >= p
                pk_bytes = [0xFF; 32];
                is_valid = false;
            } else if i % 19 == 0 && !msg.is_empty() {
                msg[0] ^= 0x80;
                is_valid = false;
            }

            assert_eq!(verify(&pk_bytes, &msg, &sig_bytes), is_valid, "1-way mismatch at {i}");

            if is_valid && i < 16 {
                let dalek_ok = pk
                    .verify_strict(&msg, &ed25519_dalek::Signature::from_bytes(&sig_bytes))
                    .is_ok();
                let ring_ok = ring::signature::UnparsedPublicKey::new(
                    &ring::signature::ED25519,
                    &pk_bytes,
                )
                .verify(&msg, &sig_bytes)
                .is_ok();
                let awslc_ok = aws_lc_rs::signature::UnparsedPublicKey::new(
                    &aws_lc_rs::signature::ED25519,
                    &pk_bytes,
                )
                .verify(&msg, &sig_bytes)
                .is_ok();
                assert!(dalek_ok && ring_ok && awslc_ok);
            }

            pubs.push(pk_bytes);
            msg_vecs.push(msg);
            sigs.push(sig_bytes);
            expected.push(is_valid);
        }

        let msg_slices: Vec<&[u8]> = msg_vecs.iter().map(|v| v.as_slice()).collect();
        for len in [0usize, 1, 3, 4, 7, 15, 16, 17, 32, 64, 128, n] {
            let mut out = vec![false; len];
            verify_batch(&pubs[..len], &msg_slices[..len], &sigs[..len], &mut out);
            assert_eq!(&out[..], &expected[..len], "ed25519 batch len={len} mismatch");
        }
    }

    #[test]
    fn batch_scalar_with_bit_252_set() {
        // A = identity removes the challenge term; R = [2^252]B.
        let mut identity = [0; 32];
        identity[0] = 1;
        let mut sig = [0; 64];
        sig[..32].copy_from_slice(&[
            184, 66, 28, 3, 173, 44, 3, 142, 172, 215, 152, 41, 19, 198, 2, 41,
            181, 212, 231, 207, 204, 139, 131, 236, 53, 199, 156, 116, 183, 173, 133, 95,
        ]);
        sig[63] = 0x10;
        assert!(verify(&identity, b"", &sig));
        assert_eq!(verify_batch_16(&[identity; 16], &[b""; 16], &[sig; 16]), [true; 16]);
    }

    #[test]
    fn batch_identity_and_noncanonical_neighbours() {
        // For A = R = identity and S = 0 the exact (uncofactored) equation holds.
        let mut identity = [0; 32];
        identity[0] = 1;
        let mut keys = [identity; 16];
        let mut sigs = [[0; 64]; 16];
        for sig in &mut sigs {
            sig[..32].copy_from_slice(&identity);
        }
        keys[1][31] = 0x80; // A encodes negative zero
        sigs[7][31] = 0x80; // R encodes negative zero
        sigs[8][..32].fill(0xff); // noncanonical R.y
        sigs[15][32..].fill(0xff); // noncanonical S
        let expected = core::array::from_fn(|i| !matches!(i, 1 | 7 | 8 | 15));
        assert_eq!(verify_batch_16(&keys, &[b""; 16], &sigs), expected);
    }

    #[test]
    fn ed25519_rfc8032_test_vector_1() {
        // RFC 8032 Section 7.1 TEST 1 (empty message)
        let pk: [u8; 32] = [
            0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b, 0xfe, 0xd3, 0xc9, 0x64,
            0x07, 0x3a, 0x0e, 0xe1, 0x72, 0xf3, 0xda, 0xa6, 0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68,
            0xf7, 0x07, 0x51, 0x1a,
        ];
        let sig: [u8; 64] = [
            0xe5, 0x56, 0x43, 0x00, 0xc3, 0x60, 0xac, 0x72, 0x90, 0x86, 0xe2, 0xcc, 0x80, 0x6e,
            0x82, 0x8a, 0x84, 0x87, 0x7f, 0x1e, 0xb8, 0xe5, 0xd9, 0x74, 0xd8, 0x73, 0xe0, 0x65,
            0x22, 0x49, 0x01, 0x55, 0x5f, 0xb8, 0x82, 0x15, 0x90, 0xa3, 0x3b, 0xac, 0xc6, 0x1e,
            0x39, 0x70, 0x1c, 0xf9, 0xb4, 0x6b, 0xd2, 0x5b, 0xf5, 0xf0, 0x59, 0x5b, 0xbe, 0x24,
            0x65, 0x51, 0x41, 0x43, 0x8e, 0x7a, 0x10, 0x0b,
        ];
        assert!(verify(&pk, b"", &sig));
        let mut bad_sig = sig;
        bad_sig[0] ^= 1;
        assert!(!verify(&pk, b"", &bad_sig));
    }
}
