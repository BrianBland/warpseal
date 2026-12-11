//! Head-to-head benchmark suite comparing `warpseal` against SOTA Rust/C libraries:
//! - Keccak-256: `tiny-keccak 2.0`, `sha3 0.10` (RustCrypto), `keccak-asm 0.1.9` (`asm-keccak`)
//! - `secp256k1` `ecrecover`: `k256 0.13` (RustCrypto CT), `libsecp256k1 0.7` (Parity pure Rust),
//!   `secp256k1 0.33` (Bitcoin Core C)

use k256::ecdsa::{RecoveryId as K256RecId, Signature as K256Sig, VerifyingKey};
use keccak_asm::Digest as KeccakAsmDigest;
use rand::{Rng, RngCore, SeedableRng, rngs::StdRng};
use secp256k1::{
    Message, Secp256k1, SecretKey,
    ecdsa::{RecoverableSignature, RecoveryId},
};
use std::hint::black_box;
use std::time::Instant;
use std::sync::{Arc, Barrier};
use tiny_keccak::{Hasher, Keccak};

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn rdtsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn rdtsc() -> u64 {
    0
}

/// Runs `f(tid, threads)` on a warm, persistent `Barrier`-synchronized threadpool
/// (1 warmup round + `rounds` timed rounds), eliminating OS thread-spawn overhead.
fn run_pool<F: Fn(usize, usize) + Send + Sync>(threads: usize, rounds: usize, f: F) -> f64 {
    let f = Arc::new(f);
    let b_start = Arc::new(Barrier::new(threads + 1));
    let b_end = Arc::new(Barrier::new(threads + 1));
    std::thread::scope(|sc| {
        for t in 0..threads {
            let f = Arc::clone(&f);
            let bs = Arc::clone(&b_start);
            let be = Arc::clone(&b_end);
            sc.spawn(move || {
                for _ in 0..=rounds {
                    bs.wait();
                    f(t, threads);
                    be.wait();
                }
            });
        }
        b_start.wait();
        b_end.wait();

        let t0 = Instant::now();
        for _ in 0..rounds {
            b_start.wait();
            b_end.wait();
        }
        t0.elapsed().as_secs_f64() / rounds as f64
    })
}

fn ref_tiny_keccak256(data: &[u8]) -> [u8; 32] {
    let mut h = Keccak::v256();
    let mut out = [0u8; 32];
    h.update(data);
    h.finalize(&mut out);
    out
}

fn ref_sha3_keccak256(data: &[u8]) -> [u8; 32] {
    let mut h = sha3::Keccak256::new();
    h.update(data);
    h.finalize().into()
}

fn ref_keccak_asm256(data: &[u8]) -> [u8; 32] {
    let mut h = keccak_asm::Keccak256::new();
    h.update(data);
    h.finalize().into()
}

fn bench_keccak_size<const N: usize>(label: &str, iters: usize) {
    let mut rng = StdRng::seed_from_u64(0x5741_5250_4B45_434B ^ (N as u64));
    let mut inputs = [[0u8; N]; 8];
    for x in &mut inputs {
        rng.fill_bytes(x);
    }

    // Verify all libraries agree bit-for-bit
    let expected = ref_tiny_keccak256(&inputs[0]);
    assert_eq!(ref_sha3_keccak256(&inputs[0]), expected);
    assert_eq!(ref_keccak_asm256(&inputs[0]), expected);
    assert_eq!(warpseal::keccak::keccak256(&inputs[0]), expected);
    assert_eq!(warpseal::keccak::keccak256_fixed_x8(&inputs)[0], expected);

    // Warmup
    for _ in 0..5_000 {
        black_box(ref_keccak_asm256(black_box(&inputs[0])));
        black_box(warpseal::keccak::keccak256(black_box(&inputs[0])));
        black_box(warpseal::keccak::keccak256_fixed_x8(black_box(&inputs)));
    }

    let run1 = |name: &str, f: fn(&[u8]) -> [u8; 32]| -> f64 {
        let t0 = Instant::now();
        let c0 = rdtsc();
        for _ in 0..iters {
            black_box(f(black_box(&inputs[0])));
        }
        let c1 = rdtsc();
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        println!(
            "keccak256 {:4} {:24} {:7.1} ns/h  ({:6.1} tsc/h)  {:5.2}M/s",
            label,
            name,
            ns,
            (c1 - c0) as f64 / iters as f64,
            1e3 / ns
        );
        ns
    };

    let _ = run1("sha3 0.10 (RustCrypto)", ref_sha3_keccak256);
    let _ = run1("tiny-keccak 2.0", ref_tiny_keccak256);
    let asm_ns = run1("keccak-asm 0.1.9", ref_keccak_asm256);
    let w1_ns = run1("warpseal (1-way)", warpseal::keccak::keccak256);

    let batch_iters = (iters / 4).max(10_000);
    let t0 = Instant::now();
    let c0 = rdtsc();
    for _ in 0..batch_iters {
        black_box(warpseal::keccak::keccak256_fixed_x8(black_box(&inputs)));
    }
    let c1 = rdtsc();
    let hashes = (batch_iters * 8) as f64;
    let w8_ns = t0.elapsed().as_nanos() as f64 / hashes;
    println!(
        "keccak256 {:4} {:24} {:7.1} ns/h  ({:6.1} tsc/h)  {:5.2}M/s  ({:.2}x vs keccak-asm)",
        label,
        "warpseal (8-way ZMM)",
        w8_ns,
        (c1 - c0) as f64 / hashes,
        1e3 / w8_ns,
        asm_ns / w8_ns
    );
    println!(
        "  -> warpseal 1-way vs keccak-asm: {:.2}x | 8-way vs keccak-asm: {:.2}x\n",
        asm_ns / w1_ns,
        asm_ns / w8_ns
    );
}

fn bench_ecrecover() {
    let secp = Secp256k1::new();
    let secp_v = Secp256k1::verification_only();
    let mut rng = StdRng::seed_from_u64(0x5741_5250_5EC9_2561);

    let n_sigs = 1024usize;
    let mut msgs = Vec::with_capacity(n_sigs);
    let mut compacts = Vec::with_capacity(n_sigs);
    let mut recids = Vec::with_capacity(n_sigs);
    for _ in 0..n_sigs {
        let mut sk_bytes = [0u8; 32];
        rng.fill(&mut sk_bytes);
        let _ = &secp;
        let sk = SecretKey::from_secret_bytes(sk_bytes).unwrap();
        let mut msg_bytes = [0u8; 32];
        rng.fill(&mut msg_bytes);
        let msg = Message::from_digest(msg_bytes);
        let rsig = RecoverableSignature::sign_ecdsa_recoverable(msg, &sk);
        let (rid, compact) = rsig.serialize_compact();
        msgs.push(msg_bytes);
        compacts.push(compact);
        recids.push(rid as u8);
    }

    // 1. k256 0.13 (RustCrypto CT)
    let k_iters = 512usize;
    let t0 = Instant::now();
    for i in 0..k_iters {
        let sig = K256Sig::from_slice(&compacts[i]).unwrap();
        let rid = K256RecId::from_byte(recids[i]).unwrap();
        let vk = VerifyingKey::recover_from_prehash(&msgs[i], &sig, rid).unwrap();
        let pt = vk.to_encoded_point(false);
        let pk64: &[u8; 64] = pt.as_bytes()[1..65].try_into().unwrap();
        black_box(warpseal::keccak::keccak256_64_address(pk64));
    }
    let k_us = t0.elapsed().as_secs_f64() * 1e6 / k_iters as f64;
    println!("ecrecover  k256 0.13 (RustCrypto CT):  {:7.2} us/sig", k_us);

    // 2. libsecp256k1 0.7 (Parity pure Rust)
    let p_iters = 1024usize;
    let t0 = Instant::now();
    for i in 0..p_iters {
        let idx = i & (n_sigs - 1);
        let msg = libsecp256k1::Message::parse(&msgs[idx]);
        let sig = libsecp256k1::Signature::parse_standard(&compacts[idx]).unwrap();
        let rid = libsecp256k1::RecoveryId::parse(recids[idx]).unwrap();
        let pk = libsecp256k1::recover(&msg, &sig, &rid).unwrap();
        let ser = pk.serialize();
        let pk64: &[u8; 64] = ser[1..65].try_into().unwrap();
        black_box(warpseal::keccak::keccak256_64_address(pk64));
    }
    let p_us = t0.elapsed().as_secs_f64() * 1e6 / p_iters as f64;
    println!("ecrecover  libsecp256k1 0.7 (Parity):  {:7.2} us/sig", p_us);

    // 3. secp256k1 0.33 (Bitcoin Core C)
    let c_iters = 4096usize;
    let t0 = Instant::now();
    for i in 0..c_iters {
        let idx = i & (n_sigs - 1);
        let rid = RecoveryId::try_from(recids[idx] as i32).unwrap();
        let sig = RecoverableSignature::from_compact(&compacts[idx], rid).unwrap();
        let _ = &secp_v;
        let pk = sig.recover_ecdsa(Message::from_digest(msgs[idx])).unwrap();
        let u = pk.serialize_uncompressed();
        let pk64: &[u8; 64] = u[1..65].try_into().unwrap();
        black_box(warpseal::keccak::keccak256_64_address(pk64));
    }
    let c_us = t0.elapsed().as_secs_f64() * 1e6 / c_iters as f64;
    println!(
        "ecrecover  secp256k1 0.33 (Core C):    {:7.2} us/sig  (1.00x)",
        c_us
    );

    // 4. warpseal 1-way
    let t0 = Instant::now();
    for i in 0..c_iters {
        let idx = i & (n_sigs - 1);
        black_box(warpseal::secp256k1::ecrecover_address(
            &msgs[idx],
            &compacts[idx],
            recids[idx],
        ));
    }
    let w1_us = t0.elapsed().as_secs_f64() * 1e6 / c_iters as f64;
    println!(
        "ecrecover  warpseal (1-way):           {:7.2} us/sig  ({:.2}x vs C)",
        w1_us,
        c_us / w1_us
    );

    // 5. warpseal 8-way
    let b8_iters = 1024usize;
    let t0 = Instant::now();
    for i in 0..b8_iters {
        let off = (i * 8) & (n_sigs - 1);
        black_box(warpseal::secp256k1::ecrecover_batch_8(
            msgs[off..off + 8].try_into().unwrap(),
            compacts[off..off + 8].try_into().unwrap(),
            recids[off..off + 8].try_into().unwrap(),
        ));
    }
    let w8_us = t0.elapsed().as_secs_f64() * 1e6 / (b8_iters * 8) as f64;
    println!(
        "ecrecover  warpseal (8-way IFMA):      {:7.2} us/sig  ({:.2}x vs C)",
        w8_us,
        c_us / w8_us
    );

    // 6. warpseal 16-way
    let b16_iters = 1024usize;
    let t0 = Instant::now();
    for i in 0..b16_iters {
        let off = (i * 16) & (n_sigs - 1);
        black_box(warpseal::secp256k1::ecrecover_batch_16(
            msgs[off..off + 16].try_into().unwrap(),
            compacts[off..off + 16].try_into().unwrap(),
            recids[off..off + 16].try_into().unwrap(),
        ));
    }
    let w16_us = t0.elapsed().as_secs_f64() * 1e6 / (b16_iters * 16) as f64;
    println!(
        "ecrecover  warpseal (16-way IFMA):     {:7.2} us/sig  ({:.2}x vs C, {:.1}x vs Parity, {:.1}x vs k256)",
        w16_us,
        c_us / w16_us,
        p_us / w16_us,
        k_us / w16_us
    );

    // Apples-to-apples multi-core throughput (16,384 signatures, warm persistent threadpool)
    let block_n = 16_384usize;
    let b_msgs: Vec<[u8; 32]> = (0..block_n).map(|i| msgs[i & (n_sigs - 1)]).collect();
    let b_sigs: Vec<[u8; 64]> = (0..block_n).map(|i| compacts[i & (n_sigs - 1)]).collect();
    let b_vs: Vec<u8> = (0..block_n).map(|i| recids[i & (n_sigs - 1)]).collect();

    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut thread_counts = vec![avail.min(16)];
    if avail >= 32 {
        thread_counts.push(32);
    }
    println!("\n--- Multi-core secp256k1 ecrecover (16,384 sigs, warm threadpool, same T vs same T) ---");
    for threads in thread_counts {
        if threads <= 1 {
            continue;
        }
        let s_k256 = run_pool(threads, 2, |tid, nt| {
            let lo = tid * block_n / nt;
            let hi = (tid + 1) * block_n / nt;
            let mut acc = 0u8;
            for i in lo..hi {
                let j = i & (n_sigs - 1);
                let sig = K256Sig::from_slice(&compacts[j]).unwrap();
                let rid = K256RecId::from_byte(recids[j]).unwrap();
                let vk = VerifyingKey::recover_from_prehash(&msgs[j], &sig, rid).unwrap();
                let u = vk.to_encoded_point(false);
                acc ^= warpseal::keccak::keccak256(&u.as_bytes()[1..])[31];
            }
            black_box(acc);
        });
        let s_lib = run_pool(threads, 2, |tid, nt| {
            let lo = tid * block_n / nt;
            let hi = (tid + 1) * block_n / nt;
            let mut acc = 0u8;
            for i in lo..hi {
                let j = i & (n_sigs - 1);
                let msg = libsecp256k1::Message::parse(&msgs[j]);
                let sig = libsecp256k1::Signature::parse_standard(&compacts[j]).unwrap();
                let rid = libsecp256k1::RecoveryId::parse(recids[j]).unwrap();
                let pk = libsecp256k1::recover(&msg, &sig, &rid).unwrap();
                let u = pk.serialize();
                acc ^= warpseal::keccak::keccak256(&u[1..])[31];
            }
            black_box(acc);
        });
        let s_c = run_pool(threads, 3, |tid, nt| {
            let lo = tid * block_n / nt;
            let hi = (tid + 1) * block_n / nt;
            let mut acc = 0u8;
            for i in lo..hi {
                let j = i & (n_sigs - 1);
                let rid = RecoveryId::try_from(recids[j] as i32).unwrap();
                let sig = RecoverableSignature::from_compact(&compacts[j], rid).unwrap();
                let pk = sig.recover_ecdsa(Message::from_digest(msgs[j])).unwrap();
                let u = pk.serialize_uncompressed();
                let pk64: &[u8; 64] = u[1..65].try_into().unwrap();
                acc ^= warpseal::keccak::keccak256_64_address(pk64)[0];
            }
            black_box(acc);
        });
        let s_w1 = run_pool(threads, 3, |tid, nt| {
            let lo = tid * block_n / nt;
            let hi = (tid + 1) * block_n / nt;
            let mut acc = 0u8;
            for i in lo..hi {
                if let Some(a) = warpseal::secp256k1::ecrecover_address(&b_msgs[i], &b_sigs[i], b_vs[i]) {
                    acc ^= a[0];
                }
            }
            black_box(acc);
        });
        let s_w16 = run_pool(threads, 8, |tid, nt| {
            let chunk = ((block_n / nt) + 15) & !15;
            let lo = (tid * chunk).min(block_n);
            let hi = ((tid + 1) * chunk).min(block_n);
            if lo < hi {
                let mut local = vec![None; hi - lo];
                warpseal::secp256k1::ecrecover_batch(&b_msgs[lo..hi], &b_sigs[lo..hi], &b_vs[lo..hi], &mut local);
                black_box(local);
            }
        });
        let kps = |s: f64| block_n as f64 / s / 1e3;
        println!("  [{}T] k256 0.13:           {:6.2} ms  ({:7.1}k/s)", threads, s_k256 * 1e3, kps(s_k256));
        println!("  [{}T] libsecp256k1 0.7:    {:6.2} ms  ({:7.1}k/s)", threads, s_lib * 1e3, kps(s_lib));
        println!("  [{}T] secp256k1 0.33 C:    {:6.2} ms  ({:7.1}k/s)  (1.00x)", threads, s_c * 1e3, kps(s_c));
        println!("  [{}T] warpseal 1-way:      {:6.2} ms  ({:7.1}k/s)  ({:.2}x vs C)", threads, s_w1 * 1e3, kps(s_w1), s_c / s_w1);
        println!("  [{}T] warpseal 16-way:     {:6.2} ms  ({:7.1}k/s, {:.2}M/s, {:.2}x vs C@{}T)", threads, s_w16 * 1e3, kps(s_w16), block_n as f64 / s_w16 / 1e6, s_c / s_w16, threads);
    }
}

fn bench_p256verify() {
    use p256::ecdsa::{
        signature::hazmat::{PrehashSigner, PrehashVerifier},
        Signature as P256Sig, SigningKey as P256Sk,
    };

    let mut rng = StdRng::seed_from_u64(0x9A56_2561);
    let n_p256 = 1024usize;
    let mut raw_msgs = Vec::with_capacity(n_p256);
    let mut p_hashes = Vec::with_capacity(n_p256);
    let mut p_sigs = Vec::with_capacity(n_p256);
    let mut p_pubs = Vec::with_capacity(n_p256);
    let mut p_pubs_sec1 = Vec::with_capacity(n_p256);
    let mut p_vks = Vec::with_capacity(n_p256);
    let mut p_rsigs = Vec::with_capacity(n_p256);

    for _ in 0..n_p256 {
        let sk = P256Sk::random(&mut rng);
        let vk = *sk.verifying_key();
        let pt = vk.to_encoded_point(false);
        let mut sec1 = [0u8; 65];
        sec1.copy_from_slice(pt.as_bytes());
        let mut pk64 = [0u8; 64];
        pk64.copy_from_slice(&sec1[1..65]);
        let mut raw = [0u8; 32];
        rng.fill(&mut raw);
        let digest = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, &raw);
        let mut hash = [0u8; 32];
        hash.copy_from_slice(digest.as_ref());
        let sig: P256Sig = sk.sign_prehash(&hash).unwrap();
        let mut sig64 = [0u8; 64];
        sig64.copy_from_slice(&sig.to_bytes());
        assert!(warpseal::secp256r1::verify(&hash, &sig64, &pk64));
        raw_msgs.push(raw);
        p_hashes.push(hash);
        p_sigs.push(sig64);
        p_pubs.push(pk64);
        p_pubs_sec1.push(sec1);
        p_vks.push(vk);
        p_rsigs.push(sig);
    }

    println!();

    // 1. p256 0.13 (RustCrypto pure Rust)
    let it_p256 = 2_000usize;
    let t0 = Instant::now();
    let mut ok_cnt = 0usize;
    for i in 0..it_p256 {
        let idx = i & (n_p256 - 1);
        ok_cnt += p_vks[idx]
            .verify_prehash(&p_hashes[idx], &p_rsigs[idx])
            .is_ok() as usize;
    }
    let us_p256 = t0.elapsed().as_secs_f64() * 1e6 / it_p256 as f64;
    black_box(ok_cnt);
    println!("p256verify  p256 0.13 (RustCrypto):   {:7.2} us/sig", us_p256);

    // 2. ring 0.17 (BoringSSL ecp_nistz256 asm)
    let it_ring = 5_000usize;
    let t0 = Instant::now();
    let mut ok_cnt = 0usize;
    for i in 0..it_ring {
        let idx = i & (n_p256 - 1);
        let pk = ring::signature::UnparsedPublicKey::new(
            &ring::signature::ECDSA_P256_SHA256_FIXED,
            &p_pubs_sec1[idx],
        );
        ok_cnt += pk.verify(&raw_msgs[idx], &p_sigs[idx]).is_ok() as usize;
    }
    let us_ring = t0.elapsed().as_secs_f64() * 1e6 / it_ring as f64;
    black_box(ok_cnt);
    println!("p256verify  ring 0.17 (BoringSSL):    {:7.2} us/sig", us_ring);

    // 3. aws-lc-rs 1 (AWS-LC ecp_nistz256 asm)
    let it_awslc = 5_000usize;
    let t0 = Instant::now();
    let mut ok_cnt = 0usize;
    for i in 0..it_awslc {
        let idx = i & (n_p256 - 1);
        let pk = aws_lc_rs::signature::UnparsedPublicKey::new(
            &aws_lc_rs::signature::ECDSA_P256_SHA256_FIXED,
            &p_pubs_sec1[idx],
        );
        ok_cnt += pk.verify(&raw_msgs[idx], &p_sigs[idx]).is_ok() as usize;
    }
    let us_awslc = t0.elapsed().as_secs_f64() * 1e6 / it_awslc as f64;
    black_box(ok_cnt);
    println!(
        "p256verify  aws-lc-rs 1 (AWS-LC C):   {:7.2} us/sig  (1.00x)",
        us_awslc
    );

    // 4. warpseal 1-way
    let it_w1 = 5_000usize;
    let t0 = Instant::now();
    let mut ok_cnt = 0usize;
    for i in 0..it_w1 {
        let idx = i & (n_p256 - 1);
        ok_cnt += warpseal::secp256r1::verify(&p_hashes[idx], &p_sigs[idx], &p_pubs[idx]) as usize;
    }
    let us_w1 = t0.elapsed().as_secs_f64() * 1e6 / it_w1 as f64;
    black_box(ok_cnt);
    println!(
        "p256verify  warpseal (1-way):         {:7.2} us/sig  ({:.2}x vs aws-lc, {:.2}x vs p256)",
        us_w1,
        us_awslc / us_w1,
        us_p256 / us_w1
    );

    // 5. warpseal 16-way IFMA
    let batches = 512usize;
    let t0 = Instant::now();
    let mut ok_cnt = 0usize;
    for b in 0..batches {
        let base = (b * 16) & (n_p256 - 1);
        let m: &[[u8; 32]; 16] = p_hashes[base..base + 16].try_into().unwrap();
        let s: &[[u8; 64]; 16] = p_sigs[base..base + 16].try_into().unwrap();
        let p: &[[u8; 64]; 16] = p_pubs[base..base + 16].try_into().unwrap();
        let out16 = warpseal::secp256r1::verify_batch_16(black_box(m), black_box(s), black_box(p));
        ok_cnt += out16.iter().filter(|&&x| x).count();
    }
    let us_w16 = t0.elapsed().as_secs_f64() * 1e6 / (batches * 16) as f64;
    assert_eq!(ok_cnt, batches * 16);
    println!(
        "p256verify  warpseal (16-way IFMA):   {:7.2} us/sig  ({:.2}x vs aws-lc, {:.2}x vs ring, {:.1}x vs p256)",
        us_w16,
        us_awslc / us_w16,
        us_ring / us_w16,
        us_p256 / us_w16
    );

    // 6. Apples-to-apples multi-core P-256 throughput (16,384 signatures, warm persistent threadpool)
    let pb_n = 16_384usize;
    let pb_m: Vec<[u8; 32]> = (0..pb_n).map(|i| p_hashes[i & (n_p256 - 1)]).collect();
    let pb_s: Vec<[u8; 64]> = (0..pb_n).map(|i| p_sigs[i & (n_p256 - 1)]).collect();
    let pb_p: Vec<[u8; 64]> = (0..pb_n).map(|i| p_pubs[i & (n_p256 - 1)]).collect();

    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut thread_counts = vec![avail.min(16)];
    if avail >= 32 {
        thread_counts.push(32);
    }
    println!("\n--- Multi-core secp256r1 P256VERIFY (16,384 sigs, warm threadpool, same T vs same T) ---");
    for threads in thread_counts {
        if threads <= 1 {
            continue;
        }
        let s_p256 = run_pool(threads, 2, |tid, nt| {
            let lo = tid * pb_n / nt;
            let hi = (tid + 1) * pb_n / nt;
            let mut ok = 0usize;
            for i in lo..hi {
                let j = i & (n_p256 - 1);
                ok += p_vks[j].verify_prehash(&p_hashes[j], &p_rsigs[j]).is_ok() as usize;
            }
            black_box(ok);
        });
        let s_ring = run_pool(threads, 3, |tid, nt| {
            let lo = tid * pb_n / nt;
            let hi = (tid + 1) * pb_n / nt;
            let mut ok = 0usize;
            for i in lo..hi {
                let j = i & (n_p256 - 1);
                let pk = ring::signature::UnparsedPublicKey::new(
                    &ring::signature::ECDSA_P256_SHA256_FIXED,
                    &p_pubs_sec1[j],
                );
                ok += pk.verify(&raw_msgs[j], &p_sigs[j]).is_ok() as usize;
            }
            black_box(ok);
        });
        let s_aws = run_pool(threads, 3, |tid, nt| {
            let lo = tid * pb_n / nt;
            let hi = (tid + 1) * pb_n / nt;
            let mut ok = 0usize;
            for i in lo..hi {
                let j = i & (n_p256 - 1);
                let pk = aws_lc_rs::signature::UnparsedPublicKey::new(
                    &aws_lc_rs::signature::ECDSA_P256_SHA256_FIXED,
                    &p_pubs_sec1[j],
                );
                ok += pk.verify(&raw_msgs[j], &p_sigs[j]).is_ok() as usize;
            }
            black_box(ok);
        });
        let s_w1 = run_pool(threads, 3, |tid, nt| {
            let lo = tid * pb_n / nt;
            let hi = (tid + 1) * pb_n / nt;
            let mut ok = 0usize;
            for i in lo..hi {
                ok += warpseal::secp256r1::verify(&pb_m[i], &pb_s[i], &pb_p[i]) as usize;
            }
            black_box(ok);
        });
        let s_w16 = run_pool(threads, 6, |tid, nt| {
            let chunk = ((pb_n / nt) + 15) & !15;
            let lo = (tid * chunk).min(pb_n);
            let hi = ((tid + 1) * chunk).min(pb_n);
            if lo < hi {
                let mut local = vec![false; hi - lo];
                warpseal::secp256r1::verify_batch(&pb_m[lo..hi], &pb_s[lo..hi], &pb_p[lo..hi], &mut local);
                black_box(local);
            }
        });
        let kps = |s: f64| pb_n as f64 / s / 1e3;
        println!("  [{}T] p256 0.13:           {:6.2} ms  ({:7.1}k/s)", threads, s_p256 * 1e3, kps(s_p256));
        println!("  [{}T] aws-lc-rs 1:         {:6.2} ms  ({:7.1}k/s)  (1.00x)", threads, s_aws * 1e3, kps(s_aws));
        println!("  [{}T] ring 0.17:           {:6.2} ms  ({:7.1}k/s)  ({:.2}x vs aws-lc)", threads, s_ring * 1e3, kps(s_ring), s_aws / s_ring);
        println!("  [{}T] warpseal 1-way:      {:6.2} ms  ({:7.1}k/s)  ({:.2}x vs aws-lc)", threads, s_w1 * 1e3, kps(s_w1), s_aws / s_w1);
        println!("  [{}T] warpseal 16-way:     {:6.2} ms  ({:7.1}k/s, {:.2}M/s, {:.2}x vs aws-lc@{}T)", threads, s_w16 * 1e3, kps(s_w16), pb_n as f64 / s_w16 / 1e6, s_aws / s_w16, threads);
    }
}

fn bench_sha256_size<const N: usize>(label: &str, iters: usize) {
    use sha2::Digest as Sha2Digest;

    let mut rng = StdRng::seed_from_u64(0x54A2_5600 + N as u64);
    let mut data = vec![[0u8; N]; 1024];
    for item in &mut data {
        rng.fill(&mut item[..]);
    }
    let mut x16_batches = Vec::with_capacity(64);
    for b in 0..64 {
        let mut arr = [[0u8; N]; 16];
        arr.copy_from_slice(&data[b * 16..b * 16 + 16]);
        x16_batches.push(arr);
    }

    // 1. sha2 0.10 (RustCrypto, SHA-NI enabled on x86_64)
    let t0 = Instant::now();
    let mut acc = 0u8;
    for i in 0..iters {
        let d = sha2::Sha256::digest(&data[i & 1023]);
        acc ^= d[0];
    }
    let ns_sha2 = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
    black_box(acc);

    // 2. ring 0.17 (BoringSSL asm)
    let t0 = Instant::now();
    let mut acc = 0u8;
    for i in 0..iters {
        let d = ring::digest::digest(&ring::digest::SHA256, &data[i & 1023]);
        acc ^= d.as_ref()[0];
    }
    let ns_ring = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
    black_box(acc);

    // 3. aws-lc-rs 1 (AWS-LC SHA-NI)
    let t0 = Instant::now();
    let mut acc = 0u8;
    for i in 0..iters {
        let d = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, &data[i & 1023]);
        acc ^= d.as_ref()[0];
    }
    let ns_awslc = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
    black_box(acc);

    // 4. warpseal 1-way (SHA-NI)
    let t0 = Instant::now();
    let mut acc = 0u8;
    for i in 0..iters {
        let d = warpseal::sha256::sha256(black_box(&data[i & 1023]));
        acc ^= d[0];
    }
    let ns_w1 = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
    black_box(acc);

    // 5. warpseal 16-way AVX-512 ZMM
    let batches = iters / 16;
    let t0 = Instant::now();
    let mut acc = 0u8;
    for i in 0..batches {
        let out = warpseal::sha256::sha256_fixed_x16(black_box(&x16_batches[i & 63]));
        acc ^= out[0][0];
    }
    let ns_w16 = t0.elapsed().as_secs_f64() * 1e9 / (batches * 16) as f64;
    black_box(acc);

    println!(
        "sha256 {:3}  sha2 0.10 (RustCrypto):   {:6.1} ns/h  {:6.1}M/s",
        label,
        ns_sha2,
        1e3 / ns_sha2
    );
    println!(
        "sha256 {:3}  ring 0.17 (BoringSSL):    {:6.1} ns/h  {:6.1}M/s",
        label,
        ns_ring,
        1e3 / ns_ring
    );
    println!(
        "sha256 {:3}  aws-lc-rs 1 (AWS-LC):     {:6.1} ns/h  {:6.1}M/s",
        label,
        ns_awslc,
        1e3 / ns_awslc
    );
    println!(
        "sha256 {:3}  warpseal (1-way SHA-NI):  {:6.1} ns/h  {:6.1}M/s  ({:.2}x vs sha2)",
        label,
        ns_w1,
        1e3 / ns_w1,
        ns_sha2 / ns_w1
    );
    println!(
        "sha256 {:3}  warpseal (16-way ZMM):    {:6.1} ns/h  {:6.1}M/s  ({:.2}x vs sha2, {:.2}x vs aws-lc)\n",
        label,
        ns_w16,
        1e3 / ns_w16,
        ns_sha2 / ns_w16,
        ns_awslc / ns_w16
    );
}

fn main() {
    println!(
        "warpseal SOTA benchmark (avx512_ifma={})\n",
        warpseal::secp256k1::has_avx512_ifma()
    );
    bench_keccak_size::<32>("32B", 200_000);
    bench_keccak_size::<64>("64B", 200_000);
    bench_sha256_size::<32>("32B", 400_000);
    bench_sha256_size::<64>("64B", 400_000);
    bench_ecrecover();
    bench_p256verify();
    bench_ed25519::<64>();
    bench_ed25519::<200>();
}

fn bench_ed25519<const MSG_LEN: usize>() {
    use ed25519_dalek::{Signature as EdSig, Signer, SigningKey as EdSk, VerifyingKey as EdVk};

    let mut rng = StdRng::seed_from_u64(0xED25_5191);
    let n = 1024usize;
    let mut pubs = Vec::with_capacity(n);
    let mut vks = Vec::with_capacity(n);
    let mut msgs = Vec::with_capacity(n);
    let mut sigs = Vec::with_capacity(n);
    let mut dsigs = Vec::with_capacity(n);

    for _ in 0..n {
        let mut seed = [0u8; 32];
        rng.fill(&mut seed);
        let sk = EdSk::from_bytes(&seed);
        let vk = sk.verifying_key();
        let mut msg = [0u8; MSG_LEN];
        rng.fill(&mut msg[..]);
        let sig = sk.sign(&msg);
        let pk_b = vk.to_bytes();
        let sig_b = sig.to_bytes();
        assert!(warpseal::ed25519::verify(&pk_b, &msg, &sig_b));
        pubs.push(pk_b);
        vks.push(vk);
        msgs.push(msg);
        sigs.push(sig_b);
        dsigs.push(sig);
    }
    let msg_slices: Vec<&[u8]> = msgs.iter().map(|m| m.as_slice()).collect();

    println!("\nEd25519: {MSG_LEN}-byte messages");

    // 1. ed25519-dalek 2 (1-way)
    let it = 5_000usize;
    let t0 = Instant::now();
    let mut ok = 0usize;
    for i in 0..it {
        let idx = i & (n - 1);
        ok += vks[idx].verify_strict(&msgs[idx], &dsigs[idx]).is_ok() as usize;
    }
    let us_dalek = t0.elapsed().as_secs_f64() * 1e6 / it as f64;
    black_box(ok);
    println!("ed25519  ed25519-dalek 2 (1-way):     {:7.2} us/sig", us_dalek);

    // 2. ed25519-dalek 2 verify_batch (16-sig all-or-nothing randomized)
    let batches = 512usize;
    let t0 = Instant::now();
    let mut ok = 0usize;
    for b in 0..batches {
        let base = (b * 16) & (n - 1);
        ok += ed25519_dalek::verify_batch(
            &msg_slices[base..base + 16],
            &dsigs[base..base + 16],
            &vks[base..base + 16],
        )
        .is_ok() as usize;
    }
    let us_dalek_b = t0.elapsed().as_secs_f64() * 1e6 / (batches * 16) as f64;
    black_box(ok);
    println!(
        "ed25519  ed25519-dalek 2 (batch16*):  {:7.2} us/sig  (*all-or-nothing)",
        us_dalek_b
    );

    // 3. ring 0.17 (BoringSSL)
    let t0 = Instant::now();
    let mut ok = 0usize;
    for i in 0..it {
        let idx = i & (n - 1);
        let pk = ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, &pubs[idx]);
        ok += pk.verify(&msgs[idx], &sigs[idx]).is_ok() as usize;
    }
    let us_ring = t0.elapsed().as_secs_f64() * 1e6 / it as f64;
    black_box(ok);
    println!("ed25519  ring 0.17 (BoringSSL):       {:7.2} us/sig", us_ring);

    // 4. aws-lc-rs 1 (AWS-LC C/asm)
    let t0 = Instant::now();
    let mut ok = 0usize;
    for i in 0..it {
        let idx = i & (n - 1);
        let pk = aws_lc_rs::signature::UnparsedPublicKey::new(
            &aws_lc_rs::signature::ED25519,
            &pubs[idx],
        );
        ok += pk.verify(&msgs[idx], &sigs[idx]).is_ok() as usize;
    }
    let us_awslc = t0.elapsed().as_secs_f64() * 1e6 / it as f64;
    black_box(ok);
    println!(
        "ed25519  aws-lc-rs 1 (AWS-LC C):      {:7.2} us/sig  (1.00x)",
        us_awslc
    );

    // 5. warpseal 1-way
    let t0 = Instant::now();
    let mut ok = 0usize;
    for i in 0..it {
        let idx = i & (n - 1);
        ok += warpseal::ed25519::verify(&pubs[idx], &msgs[idx], &sigs[idx]) as usize;
    }
    let us_w1 = t0.elapsed().as_secs_f64() * 1e6 / it as f64;
    black_box(ok);
    println!(
        "ed25519  warpseal (1-way):            {:7.2} us/sig  ({:.2}x vs aws-lc, {:.2}x vs dalek)",
        us_w1,
        us_awslc / us_w1,
        us_dalek / us_w1
    );

    // 6. warpseal 16-way IFMA (exact independent [bool; 16]!)
    let t0 = Instant::now();
    let mut ok = 0usize;
    for b in 0..batches {
        let base = (b * 16) & (n - 1);
        let p: &[[u8; 32]; 16] = pubs[base..base + 16].try_into().unwrap();
        let m: &[&[u8]; 16] = msg_slices[base..base + 16].try_into().unwrap();
        let s: &[[u8; 64]; 16] = sigs[base..base + 16].try_into().unwrap();
        let out = warpseal::ed25519::verify_batch_16(black_box(p), black_box(m), black_box(s));
        ok += out.iter().filter(|&&x| x).count();
    }
    let us_w16 = t0.elapsed().as_secs_f64() * 1e6 / (batches * 16) as f64;
    assert_eq!(ok, batches * 16);
    println!(
        "ed25519  warpseal (16-way IFMA):      {:7.2} us/sig  ({:.2}x vs aws-lc, {:.2}x vs dalek, {:.2}x vs dalek-batch)",
        us_w16,
        us_awslc / us_w16,
        us_dalek / us_w16,
        us_dalek_b / us_w16
    );

    // Compare at the caller-visible batch sizes used by narya, including the
    // cost of underfilling the SIMD kernel at batch 8.
    for width in [8, 64] {
        let mut out = vec![false; width];
        let count = batches * 16;
        let start = Instant::now();
        let mut ok = 0;
        for i in (0..count).step_by(width) {
            let base = i % n;
            let range = base..base + width;
            warpseal::ed25519::verify_batch(
                black_box(&pubs[range.clone()]),
                black_box(&msg_slices[range.clone()]),
                black_box(&sigs[range]),
                &mut out,
            );
            ok += out.iter().filter(|&&v| v).count();
        }
        let us = start.elapsed().as_secs_f64() * 1e6 / count as f64;
        assert_eq!(ok, count);
        println!("ed25519  warpseal (batch {width}): {us:.3} us/sig");
    }

    // 7. Apples-to-apples multi-core Ed25519 throughput (16,384 signatures, warm persistent threadpool)
    let bn = 16_384usize;
    let bp: Vec<[u8; 32]> = (0..bn).map(|i| pubs[i & (n - 1)]).collect();
    let bm: Vec<&[u8]> = (0..bn).map(|i| msgs[i & (n - 1)].as_slice()).collect();
    let bs: Vec<[u8; 64]> = (0..bn).map(|i| sigs[i & (n - 1)]).collect();
    let b_vks: Vec<EdVk> = (0..bn).map(|i| vks[i & (n - 1)]).collect();
    let b_dsigs: Vec<EdSig> = (0..bn).map(|i| dsigs[i & (n - 1)]).collect();

    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut thread_counts = vec![avail.min(16)];
    if avail >= 32 {
        thread_counts.push(32);
    }
    println!("\n--- Multi-core ed25519 (16,384 sigs, warm threadpool, same T vs same T) ---");
    for threads in thread_counts {
        if threads <= 1 {
            continue;
        }
        let s_ring = run_pool(threads, 3, |tid, nt| {
            let lo = tid * bn / nt;
            let hi = (tid + 1) * bn / nt;
            let mut ok = 0usize;
            for i in lo..hi {
                let pk = ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, &bp[i]);
                ok += pk.verify(bm[i], &bs[i]).is_ok() as usize;
            }
            black_box(ok);
        });
        let s_dalek = run_pool(threads, 3, |tid, nt| {
            let lo = tid * bn / nt;
            let hi = (tid + 1) * bn / nt;
            let mut ok = 0usize;
            for i in lo..hi {
                ok += b_vks[i].verify_strict(bm[i], &b_dsigs[i]).is_ok() as usize;
            }
            black_box(ok);
        });
        let s_aws = run_pool(threads, 3, |tid, nt| {
            let lo = tid * bn / nt;
            let hi = (tid + 1) * bn / nt;
            let mut ok = 0usize;
            for i in lo..hi {
                let pk = aws_lc_rs::signature::UnparsedPublicKey::new(&aws_lc_rs::signature::ED25519, &bp[i]);
                ok += pk.verify(bm[i], &bs[i]).is_ok() as usize;
            }
            black_box(ok);
        });
        let s_dalek_b = run_pool(threads, 4, |tid, nt| {
            let chunk = ((bn / nt) + 15) & !15;
            let lo = (tid * chunk).min(bn);
            let hi = ((tid + 1) * chunk).min(bn);
            let mut ok = 0usize;
            let mut i = lo;
            while i + 16 <= hi {
                ok += ed25519_dalek::verify_batch(&bm[i..i + 16], &b_dsigs[i..i + 16], &b_vks[i..i + 16]).is_ok() as usize;
                i += 16;
            }
            black_box(ok);
        });
        let s_w16 = run_pool(threads, 6, |tid, nt| {
            let chunk = ((bn / nt) + 15) & !15;
            let lo = (tid * chunk).min(bn);
            let hi = ((tid + 1) * chunk).min(bn);
            if lo < hi {
                let mut local = vec![false; hi - lo];
                warpseal::ed25519::verify_batch(&bp[lo..hi], &bm[lo..hi], &bs[lo..hi], &mut local);
                black_box(local);
            }
        });
        let kps = |s: f64| bn as f64 / s / 1e3;
        println!("  [{}T] ring 0.17:           {:6.2} ms  ({:7.1}k/s)", threads, s_ring * 1e3, kps(s_ring));
        println!("  [{}T] ed25519-dalek 2:     {:6.2} ms  ({:7.1}k/s)", threads, s_dalek * 1e3, kps(s_dalek));
        println!("  [{}T] aws-lc-rs 1:         {:6.2} ms  ({:7.1}k/s)  (1.00x)", threads, s_aws * 1e3, kps(s_aws));
        println!("  [{}T] dalek 2 batch16*:    {:6.2} ms  ({:7.1}k/s)  ({:.2}x vs aws-lc)", threads, s_dalek_b * 1e3, kps(s_dalek_b), s_aws / s_dalek_b);
        println!("  [{}T] warpseal 16-way:     {:6.2} ms  ({:7.1}k/s, {:.2}M/s, {:.2}x vs aws-lc / {:.2}x vs dalek*@{}T)", threads, s_w16 * 1e3, kps(s_w16), bn as f64 / s_w16 / 1e6, s_aws / s_w16, s_dalek_b / s_w16, threads);
    }
}
