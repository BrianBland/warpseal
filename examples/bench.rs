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

    // Batched throughput (16,384 signatures): 1 thread vs 16 threads
    let block_n = 16_384usize;
    let b_msgs: Vec<[u8; 32]> = (0..block_n).map(|i| msgs[i & (n_sigs - 1)]).collect();
    let b_sigs: Vec<[u8; 64]> = (0..block_n).map(|i| compacts[i & (n_sigs - 1)]).collect();
    let b_vs: Vec<u8> = (0..block_n).map(|i| recids[i & (n_sigs - 1)]).collect();
    let mut b_out = vec![None; block_n];

    let t0 = Instant::now();
    warpseal::secp256k1::ecrecover_batch(&b_msgs, &b_sigs, &b_vs, &mut b_out);
    let ms_1c = t0.elapsed().as_secs_f64() * 1e3;
    black_box(&b_out);

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(1);
    let chunk = block_n.div_ceil(threads);
    let t0 = Instant::now();
    std::thread::scope(|sc| {
        for ((mc, sc_chunk), vc) in b_msgs
            .chunks(chunk)
            .zip(b_sigs.chunks(chunk))
            .zip(b_vs.chunks(chunk))
        {
            sc.spawn(move || {
                let mut local = vec![None; mc.len()];
                warpseal::secp256k1::ecrecover_batch(mc, sc_chunk, vc, &mut local);
                black_box(local);
            });
        }
    });
    let ms_mt = t0.elapsed().as_secs_f64() * 1e3;

    println!("\n--- Batched throughput (16,384 signatures) ---");
    println!(
        "  secp256k1 0.33 C (1 thread, est):    {:6.2} ms  ({:.2} us/sig)",
        c_us * block_n as f64 / 1e3,
        c_us
    );
    println!(
        "  warpseal batch (1 thread):           {:6.2} ms  ({:.2} us/sig)",
        ms_1c,
        ms_1c * 1e3 / block_n as f64
    );
    println!(
        "  warpseal batch ({:2} threads):         {:6.2} ms  ({:.2} us/sig, {:.2}M sig/s)",
        threads,
        ms_mt,
        ms_mt * 1e3 / block_n as f64,
        block_n as f64 / (ms_mt * 1e3)
    );
}

fn main() {
    println!(
        "warpseal SOTA benchmark (avx512_ifma={})\n",
        warpseal::secp256k1::has_avx512_ifma()
    );
    bench_keccak_size::<32>("32B", 200_000);
    bench_keccak_size::<64>("64B", 200_000);
    bench_ecrecover();
}
