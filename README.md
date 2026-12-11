<p align="center">
  <img src="assets/logo.png" alt="warpseal" width="220">
</p>

<h1 align="center">warpseal</h1>

<p align="center">
  Zero-dependency, high-throughput <strong>public-input</strong> cryptography in Rust with runtime x86-64 SIMD dispatch.
</p>

- **Zero runtime dependencies**: pure Rust + inline assembly, no C toolchain.
- **`secp256k1` `ecrecover`**: **3.06 µs/sig** 16-way IFMA (**7.5×** vs `secp256k1` C, **36×** vs `k256`), **2.26M sig/s** on 16 threads, **17.69 µs** 1-way native (`19.03 µs` `x86-64-v3`).
- **`secp256r1` (`P256VERIFY`)**: **5.84 µs/sig** 16-way IFMA (**5.4×** vs `aws-lc-rs`, **5.2×** vs `ring`, **22×** vs `p256`), **1.68M sig/s** on 16 threads, **30.54 µs** 1-way (matching `aws-lc-rs`/`ring` asm).
- **`ed25519`**: **4.97 µs/sig** 16-way IFMA with exact per-sig `[bool; 16]` (**4.0×** vs `aws-lc-rs`, **4.9×** vs `ed25519-dalek`, **2.1×** vs `ed25519-dalek` randomized batch, **5.6×** vs `ring`), **2.00M sig/s** on 16 threads.
- **Keccak-256 (32B)**: **18.7 ns/hash** 8-way ZMM (`53.6M/s`, **10.7×–13.9×** vs `keccak-asm 0.1.9`) and **147.6 ns/hash** 1-way (**1.35×–1.76×** vs `keccak-asm`).
- **SHA-256 (32B)**: **12.3 ns/hash** 16-way ZMM (`81.0M/s`, **2.8×** vs `sha2`, **3.1×** vs `aws-lc-rs`, **5.0×** vs `ring`) and **17.2 ns/hash** 1-way SHA-NI (**2.0×** vs `sha2`).
- **Portable runtime dispatch**: standard `-C target-cpu=x86-64-v3` binaries dispatch BMI2+ADX, SHA-NI, AVX-512VL, and AVX-512 IFMA automatically, with portable fallbacks on ARM64 and older x86-64 CPUs.

> **Variable-time public inputs only.** Do not pass secret keys, private nonces, or confidential witness data to `warpseal`.

---

## Benchmarks

Measured on **AMD Ryzen AI MAX+ 395 (Zen 5, 16c/32t)** against `secp256k1 0.33.1`, `libsecp256k1 0.7.2`, `k256 0.13.4`, `aws-lc-rs 1.19.0`, `ring 0.17.14`, `p256 0.13.2`, `ed25519-dalek 2.2.0`, `keccak-asm 0.1.9`, `sha3 0.10.9`, `sha2 0.10.9`, and `tiny-keccak 2.0.2`. Single-core runs pinned with `taskset -c 2`.

### `secp256k1` `ecrecover` (Recovery + Keccak-256 → 20B Address)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-ecrecover-dark.svg">
  <img alt="Zen 5 secp256k1 ecrecover latency and throughput comparison" src="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-ecrecover-light.svg">
</picture>

| Implementation | Portable `x86-64-v3` | Native Zen 5 | vs `secp256k1` C |
|---|---:|---:|---:|
| `k256 0.13` (RustCrypto CT) | 110.45 µs/sig | 108.41 µs/sig | 0.21× |
| `libsecp256k1 0.7` (Parity Rust) | 98.18 µs/sig | 100.62 µs/sig | 0.23× |
| `secp256k1 0.33` (Bitcoin Core C) | 23.01 µs/sig | 22.74 µs/sig | 1.00× |
| `warpseal` 1-way (BMI2+ADX) | **19.03 µs/sig** | **17.69 µs/sig** | **1.21×–1.29×** |
| `warpseal` 8-way (AVX-512 IFMA) | **4.24 µs/sig** | **4.20 µs/sig** | **5.42×** |
| `warpseal` 16-way (`2×8` AVX-512 IFMA) | **3.06 µs/sig** | **2.98 µs/sig** | **7.52×–7.63×** |
| `warpseal` batch (16,384 sigs, 1T / 16T) | **49.6 ms / 7.25 ms** (`2.26M/s`) | **48.9 ms / 8.32 ms** | **7.6× / 52×** |

### `secp256r1` (`P256VERIFY` / RIP-7212 / EIP-7951)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-p256-dark.svg">
  <img alt="Zen 5 secp256r1 P256VERIFY latency and throughput comparison" src="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-p256-light.svg">
</picture>

| Implementation | Portable `x86-64-v3` | Native Zen 5 | vs `aws-lc-rs` |
|---|---:|---:|---:|
| `p256 0.13` (RustCrypto) | 129.63 µs/sig | 137.51 µs/sig | 0.24× |
| `aws-lc-rs 1` (AWS-LC `ecp_nistz256` C/asm) | 31.30 µs/sig | 31.45 µs/sig | 1.00× |
| `ring 0.17` (BoringSSL `ecp_nistz256` C/asm) | 30.35 µs/sig | 30.39 µs/sig | 1.03× |
| `warpseal` 1-way (Gueron-Krasnov BMI2+ADX) | **30.54 µs/sig** | **30.52 µs/sig** | **1.03×** |
| `warpseal` 16-way (`2×8` AVX-512 IFMA) | **5.84 µs/sig** | **5.81 µs/sig** | **5.36×–5.41×** |
| `warpseal` batch (16,384 sigs, 1T / 16T) | **95.7 ms / 9.76 ms** (`1.68M/s`) | **95.2 ms / 13.8 ms** | **5.4× / 52×** |

### `ed25519` (Exact Per-Signature Verification)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-ed25519-dark.svg">
  <img alt="Zen 5 Ed25519 verify latency and throughput comparison" src="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-ed25519-light.svg">
</picture>

| Implementation | Portable `x86-64-v3` | Throughput | vs `aws-lc-rs` |
|---|---:|---:|---:|
| `ring 0.17` (BoringSSL) | 27.72 µs/sig | 36.1k/s | 0.72× |
| `ed25519-dalek 2` (1-way) | 24.56 µs/sig | 40.7k/s | 0.81× |
| `aws-lc-rs 1` (AWS-LC C/asm) | 19.93 µs/sig | 50.2k/s | 1.00× |
| `ed25519-dalek 2` (`verify_batch` 16, *all-or-nothing*) | 10.67 µs/sig | 93.7k/s | 1.87× |
| `warpseal` 16-way IFMA (exact `[bool; 16]`, 1T) | **4.97 µs/sig** | **201k/s** | **4.01×** |
| `warpseal` batch (16,384 sigs, 16T) | **8.18 ms** (`0.50 µs/sig`) | **2.00M/s** | **39.3×** |

### Keccak-256 (32B & 64B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-keccak-dark.svg">
  <img alt="Zen 5 32B Keccak-256 latency and throughput comparison" src="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-keccak-light.svg">
</picture>

| Implementation | 32B (`x86-64-v3`) | 32B (`native`) | 64B (`x86-64-v3`) | vs `keccak-asm` (32B) |
|---|---:|---:|---:|---:|
| `keccak-asm 0.1.9` | 259.9 ns/h | 203.4 ns/h | 258.9 ns/h | 1.00× |
| `tiny-keccak 2.0` | 210.5 ns/h | 207.3 ns/h | 207.7 ns/h | 1.23× / 0.98× |
| `sha3 0.10` (RustCrypto) | 197.5 ns/h | 302.2 ns/h | 198.5 ns/h | 1.32× / 0.67× |
| `warpseal` 1-way (AVX-512VL) | **147.6 ns/h** | **151.1 ns/h** | **147.9 ns/h** | **1.76× / 1.35×** |
| `warpseal` 8-way (AVX-512 ZMM) | **18.7 ns/h** (`53.6M/s`) | **19.0 ns/h** (`52.7M/s`) | **28.9 ns/h** (`34.6M/s`) | **13.9× / 10.7×** |

### SHA-256 (32B & 64B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-sha256-dark.svg">
  <img alt="Zen 5 32B SHA-256 latency and throughput comparison" src="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-sha256-light.svg">
</picture>

| Implementation | 32B (`x86-64-v3`) | 64B (`x86-64-v3`) | vs `sha2` (32B) | vs `aws-lc-rs` (32B) |
|---|---:|---:|---:|---:|
| `ring 0.17` (BoringSSL) | 61.1 ns/h (`16.4M/s`) | 88.8 ns/h (`11.3M/s`) | 0.56× | 0.62× |
| `aws-lc-rs 1` (AWS-LC) | 38.0 ns/h (`26.3M/s`) | 54.6 ns/h (`18.3M/s`) | 0.90× | 1.00× |
| `sha2 0.10` (RustCrypto) | 34.3 ns/h (`29.2M/s`) | 56.8 ns/h (`17.6M/s`) | 1.00× | 1.11× |
| `warpseal` 1-way (SHA-NI) | **17.2 ns/h** (`58.1M/s`) | **36.0 ns/h** (`27.8M/s`) | **1.99×** | **2.21×** |
| `warpseal` 16-way (AVX-512 ZMM) | **12.3 ns/h** (`81.0M/s`) | **26.4 ns/h** (`37.8M/s`) | **2.78×** | **3.08×** |

Reproduce:

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo run --release --example bench
```

---

## Quick Start

```rust
use warpseal::keccak::{keccak256, keccak256_fixed_x8};
use warpseal::secp256k1::{ecrecover_address, ecrecover_batch, ecrecover_precompile};
use warpseal::secp256r1::{p256verify_precompile, verify as p256_verify, verify_batch as p256_verify_batch};

// secp256k1 ecrecover (single, batch, and EVM 0x01 precompile)
let addr: Option<[u8; 20]> = ecrecover_address(&msg_hash, &sig64, recid);
let mut addrs = vec![None; msgs.len()];
ecrecover_batch(&msgs, &sigs, &recids, &mut addrs);
let precompile_out: Option<[u8; 32]> = ecrecover_precompile(&evm_0x01_input);

// secp256r1 / P256VERIFY (single, batch, and RIP-7212 / EIP-7951 0x0100 precompile)
let ok: bool = p256_verify(&msg_hash, &sig64, &pubkey64);
let mut oks = vec![false; msgs.len()];
p256_verify_batch(&msgs, &sigs, &pubkeys, &mut oks);
let precompile_ok: bool = p256verify_precompile(&evm_0x0100_input);

// Keccak-256 (1-way AVX-512VL and 8-way AVX-512 ZMM)
let digest: [u8; 32] = keccak256(b"hello warpseal");
let digests: [[u8; 32]; 8] = keccak256_fixed_x8(&eight_32byte_keys);

// Ed25519 (single and exact per-sig batched verification)
let ed_ok: bool = warpseal::ed25519::verify(&pubkey32, b"msg", &sig64);
let mut ed_oks = vec![false; pubkeys.len()];
warpseal::ed25519::verify_batch(&pubkeys, &msg_slices, &sigs, &mut ed_oks);

// SHA-256 (1-way hardware SHA-NI and 16-way AVX-512 ZMM)
let sha: [u8; 32] = warpseal::sha256::sha256(b"hello warpseal");
let shas: [[u8; 32]; 16] = warpseal::sha256::sha256_fixed_x16(&sixteen_32byte_keys);
```

---

## Architecture

```text
src/
├── lib.rs                 # Public exports & security model
├── safegcd.rs             # Shared divsteps-62 SafeGCD modular inverse (any odd 256-bit modulus)
├── ed25519/
│   ├── mod.rs             # Public API, differential tests vs ed25519-dalek / aws-lc-rs / ring
│   ├── sha512.rs          # Zero-dep SHA-512 (1-way + 8-way AVX-512 ZMM)
│   ├── field.rs           # 5x51 F_{2^255-19} arithmetic
│   ├── scalar.rs          # Canonical s < L & 512-bit SHA-512 reduction mod L
│   ├── ecmul.rs           # 1-way complete Edwards [s]B - [k]A == R (zero final inv)
│   └── ifma_16x.rs        # 16-way (2x8) AVX-512 IFMA 5x51 (50 vpmadd52 mul, 30 sqr, exact [bool; 16])
├── keccak/
│   ├── mod.rs             # Runtime dispatch (keccak256, keccak256_x8, keccak256_fixed_x8, keccak256_batch)
│   ├── scalar.rs          # Portable scalar Keccak-f[1600]
│   ├── avx512.rs          # 1-way AVX-512VL (vpternlogq + vprolq + pruned Round 23 + 32B/64B fast paths)
│   └── avx512_x8.rs       # 8-way AVX-512 ZMM (sparse Round 0 for 32B, fused 64B address path)
├── secp256k1/
│   ├── mod.rs             # Public API, EVM 0x01 precompile, differential & edge-case tests
│   ├── field.rs           # 4x64 F_p arithmetic with runtime BMI2+ADX assembly dispatch
│   ├── scalar.rs          # 4x64 scalar mod n & GLV endomorphism split
│   ├── ecmul.rs           # 1-way GLV 4-stream Strauss-Shamir wNAF with co-Z R table
│   ├── ifma_8x.rs         # 8-way AVX-512 IFMA (5x52 limbs) batched recovery
│   └── ifma_16x.rs        # 16-way (2x8 interleaved) AVX-512 IFMA, branchless select/gather/Booth
├── secp256r1/
│   ├── mod.rs             # Public API, RIP-7212/EIP-7951 precompile, differential & edge-case tests
│   ├── field.rs           # 4x64 Montgomery F_p with Gueron-Krasnov BMI2+ADX inline assembly
│   ├── scalar.rs          # 4x64 Montgomery scalar mod n + SafeGCD inverse
│   ├── ecmul.rs           # 1-way a=-3 dbl-2001-b + wNAF + odd-only Q table + projective X check
│   └── ifma_16x.rs        # 16-way (2x8) AVX-512 IFMA 5x52 sparse Montgomery + zero-IFMA fold_256
└── sha256/
    └── mod.rs             # 1-way hardware SHA-NI + 16-way AVX-512 ZMM (vpternlogd + vprord)
```

## Verification

`cargo test --release` checks `warpseal` bit-for-bit against `secp256k1 0.33`, `p256 0.13`, `aws-lc-rs 1`, `ring 0.17`, and `tiny-keccak 2.0`:
- `secp256k1`: 4,000+ differential vectors + 27+ edge cases (`0..=33` batch sizes, `recid ∈ {0..3, 4, 255}`, `r = p - n`, non-residues, high-`s`, `Q = O`, `Q = 2G`).
- `secp256r1`: 512 mixed valid / high-`s` / off-curve / invalid vectors + cross-checks against `aws-lc-rs` & `ring` + EIP-7951 edge cases (`len != 160`, `r/s ∈ {0, n}`, `qx/qy >= p`, `h >= n`, `Q = G -> 2G`, `Q = -G -> O`).
- `keccak`: exhaustive lengths `0..=420` bytes + heterogeneous 8-way batches across 136-byte rate boundaries.

## Roadmap

- `bn254` & `bls12-381` precompile / pairing acceleration
- `blake2b` (`BLAKE2F` precompile `0x09`)
- ARM64 (`sha3` / NEON) backends

## License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option.
