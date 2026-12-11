<p align="center">
  <img src="assets/logo.png" alt="warpseal" width="220">
</p>

<h1 align="center">warpseal</h1>

<p align="center">
  Zero-dependency, high-throughput <strong>public-input</strong> cryptography in Rust with runtime x86-64 SIMD dispatch.
</p>

- **Zero runtime dependencies**: pure Rust + inline assembly, no C toolchain.
- **`secp256k1` `ecrecover`**: **3.06 µs/sig** 16-way IFMA on 1T (**7.5×** vs `secp256k1` C, **36×** vs `k256`); **3.11M/s** on 16T / **4.06M/s** on 32T (**6.5×** vs `secp256k1` C at the same thread count).
- **`secp256r1` (`P256VERIFY`)**: **5.84 µs/sig** 16-way IFMA on 1T (**5.4×** vs `aws-lc-rs`, **5.2×** vs `ring`, **22×** vs `p256`); **1.87M/s** on 16T / **2.24M/s** on 32T (**5.0×–5.1×** vs `aws-lc-rs` at the same thread count).
- **`ed25519`**: **3.57 µs/sig** (`x86-64-v3`) / **3.07 µs/sig** (`native`) 16-way IFMA on 1T with exact per-sig `[bool; 16]` (**5.6×–6.5×** vs `aws-lc-rs`, **3.0×–3.3×** vs `ed25519-dalek` batch); **2.80M/s** on 16T / **3.16M/s** (`3.88M/s` `native`) on 32T.
- **Keccak-256 (32B)**: **18.7 ns/hash** 8-way ZMM (`53.6M/s`, **10.7×–13.9×** vs `keccak-asm 0.1.9`) and **147.6 ns/hash** 1-way (**1.35×–1.76×** vs `keccak-asm`).
- **SHA-256 (32B)**: **12.3 ns/hash** 16-way ZMM (`81.0M/s`, **2.8×** vs `sha2`, **3.1×** vs `aws-lc-rs`, **5.0×** vs `ring`) and **17.2 ns/hash** 1-way SHA-NI (**2.0×** vs `sha2`).
- **Portable runtime dispatch**: standard `-C target-cpu=x86-64-v3` binaries dispatch BMI2+ADX, SHA-NI, AVX-512VL, and AVX-512 IFMA automatically, with portable fallbacks on ARM64 and older x86-64 CPUs.

> **Variable-time public inputs only.** Do not pass secret keys, private nonces, or confidential witness data to `warpseal`.

---

## Benchmarks

Measured on **AMD Ryzen AI MAX+ 395 (Zen 5, 16c/32t)** with portable `-C target-cpu=x86-64-v3` binaries against `secp256k1 0.33.1`, `libsecp256k1 0.7.2`, `k256 0.13.4`, `aws-lc-rs 1.19.0`, `ring 0.17.14`, `p256 0.13.2`, `ed25519-dalek 2.2.0`, `keccak-asm 0.1.9`, `sha3 0.10.9`, `sha2 0.10.9`, and `tiny-keccak 2.0.2`. Single-core runs are pinned (`taskset -c 2`); multi-core runs compare every library on the same warm, barrier-synchronized threadpool (16,384 signatures). All speedups compare identical thread counts (`1T vs 1T`, `16T vs 16T`, `32T vs 32T`).

### `secp256k1` `ecrecover` (Recovery + Keccak-256 → 20B Address)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-ecrecover-dark.svg">
  <img alt="Zen 5 secp256k1 ecrecover latency and throughput comparison" src="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-ecrecover-light.svg">
</picture>

| Implementation | 1T Latency (`x86-64-v3`) | 1T vs C | 16T Pool (16,384 sigs) | 32T SMT Pool | Same-T vs C (16T / 32T) |
|---|---:|---:|---:|---:|---:|
| `k256 0.13` (RustCrypto CT) | 110.45 µs/sig | 0.21× | 114k/s (144.3 ms) | 141k/s | 0.24× / 0.22× |
| `libsecp256k1 0.7` (Parity Rust) | 98.18 µs/sig | 0.23× | 132k/s (124.5 ms) | 140k/s | 0.28× / 0.22× |
| `secp256k1 0.33` (Bitcoin Core C) | 23.01 µs/sig | 1.00× | 474k/s (34.5 ms) | 628k/s | 1.00× / 1.00× |
| `warpseal` 1-way (BMI2+ADX) | **19.03 µs/sig** *(17.69 nat)* | **1.21×** | **599k/s** (27.3 ms) | **892k/s** | **1.26× / 1.42×** |
| `warpseal` 8-way (AVX-512 IFMA) | **4.24 µs/sig** | **5.42×** | — | — | — |
| `warpseal` 16-way (`2×8` AVX-512 IFMA) | **3.06 µs/sig** *(2.98 nat)* | **7.52×** | **3.11M/s** (5.27 ms) | **4.06M/s** (4.04 ms) | **6.55× / 6.46×** |

### `secp256r1` (`P256VERIFY` / RIP-7212 / EIP-7951)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-p256-dark.svg">
  <img alt="Zen 5 secp256r1 P256VERIFY latency and throughput comparison" src="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-p256-light.svg">
</picture>

| Implementation | 1T Latency (`x86-64-v3`) | 1T vs `aws-lc` | 16T Pool (16,384 sigs) | 32T SMT Pool | Same-T vs `aws-lc` (16T / 32T) |
|---|---:|---:|---:|---:|---:|
| `p256 0.13` (RustCrypto) | 129.63 µs/sig | 0.24× | 93.6k/s (175.1 ms) | 111k/s | 0.25× / 0.25× |
| `aws-lc-rs 1` (AWS-LC `ecp_nistz256`) | 31.30 µs/sig | 1.00× | 373k/s (43.9 ms) | 438k/s | 1.00× / 1.00× |
| `ring 0.17` (BoringSSL `ecp_nistz256`) | 30.35 µs/sig | 1.03× | 338k/s (48.4 ms) | 497k/s | 0.91× / 1.13× |
| `warpseal` 1-way (BMI2+ADX) | **30.54 µs/sig** | **1.03×** | **374k/s** (43.8 ms) | **492k/s** | **1.00× / 1.12×** |
| `warpseal` 16-way (`2×8` AVX-512 IFMA) | **5.84 µs/sig** *(5.81 nat)* | **5.36×** | **1.87M/s** (8.78 ms) | **2.24M/s** (7.31 ms) | **5.00× / 5.12×** |

### `ed25519` (Exact Per-Signature Verification)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-ed25519-dark.svg">
  <img alt="Zen 5 Ed25519 verify latency and throughput comparison" src="https://raw.githubusercontent.com/brianbland/warpseal/main/docs/charts/zen5-ed25519-light.svg">
</picture>

| Implementation | 1T Latency (`x86-64-v3`) | 1T vs `aws-lc` | 16T Pool (16,384 sigs) | 32T SMT Pool | Same-T vs `aws-lc` (16T / 32T) |
|---|---:|---:|---:|---:|---:|
| `ring 0.17` (BoringSSL) | 27.89 µs/sig | 0.72× | 458k/s (35.8 ms) | 545k/s | 0.88× / 0.74× |
| `ed25519-dalek 2` (1-way) | 25.70 µs/sig | 0.78× | 478k/s (34.3 ms) | 686k/s | 0.91× / 0.93× |
| `aws-lc-rs 1` (AWS-LC C/asm) | 19.95 µs/sig | 1.00× | 523k/s (31.3 ms) | 740k/s | 1.00× / 1.00× |
| `ed25519-dalek 2` (`verify_batch` 16\*) | 10.85 µs/sig | 1.84× | 1.21M/s (13.5 ms) | 1.49M/s | 2.32× / 2.01× |
| `warpseal` 16-way IFMA (exact `[bool; 16]`) | **3.57 µs/sig** *(3.07 nat)* | **5.59×** *(6.47× nat)* | **2.80M/s** *(2.87M nat)* | **3.16M/s** *(3.88M nat)* | **5.36× / 4.27×** *(5.25× nat; 2.13–2.31× vs `dalek`\*)* |

*\*`ed25519-dalek::verify_batch` returns a single all-or-nothing `Result`; `warpseal` returns an exact per-signature `[bool; 16]`. All-core 16T scaling is ~9.5–10.8× over 1T on this Zen 5 APU because 1T boosts to ~5.15 GHz while all-core AVX-512 load runs at lower TDP-limited clocks; SIMD batching and multithreading still multiply cleanly across all thread counts.*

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

### Head-to-Head vs Specialized AVX-512 C / Asm Libraries (Pinned Zen 5, 1 Core, `native`)

| Primitive | Specialized AVX-512 Competitor | Competitor | `warpseal` (`native`) | Speedup |
|---|---|---:|---:|---:|
| `secp256k1` `ecrecover` | `atomicincrement/asmcrypto` (8-way AVX-512) | 15.93 µs/sig | **2.98 µs/sig** | **5.34×** |
| `secp256r1` (`P256VERIFY`) | Intel `ipp-crypto` `crypto_mb` (`mbx_nistp256_ecdsa_verify_mb8`) | 9.89 µs/sig | **5.76 µs/sig** | **1.72×** |
| `Keccak-256` (32B) | Official `XKCP` (`KeccakP1600times8_AVX512`, `AddLanesAll`) | 24.9 ns/h *(181.7 ns 1-way)* | **18.6 ns/h** *(148.6 ns 1-way)* | **1.34×** *(1.22× 1-way)* |
| `SHA-256` (32B) | Intel `isa-l_crypto` (`isal_sha256_ctx_mgr_submit`, AVX-512)\* | 41.7 ns/h | **10.4 ns/h** | **4.01×** |
| `Ed25519` (200B, exact) | `narya-ed25519` (Go + AVX-512 IFMA asm, batch 64) | 3.59 µs/sig *(5.00 µs `crypto_mb`)* | **3.12 µs/sig** *(3.07 µs 64B)* | **1.15×** *(1.60× `crypto_mb`)* |

*\*Intel `isa-l_crypto`'s raw unpadded 16-lane assembly compress kernel (`sha256_mb_x16_avx512`) floors at `9.9 ns/h` (1-block) / `16.4 ns/h` (2-block); `warpseal`'s full end-to-end 32B digest (`10.4 ns/h`) is within 5% of that raw kernel floor while running 4× faster than ISA-L's public multi-buffer manager API.*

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
- **Formal verification ([`proofs/`](proofs/README.md))**: 51 Z3 SMT theorem groups (`python3 -B proofs/verify.py`, ~1.3s) machine-checking 52-bit IFMA limb bounds, no-overflow closure, `mod p` congruence, Booth/wNAF scalar recoding, and the Ed25519 Y-first finalizer + 16-lane batch inversion.

## Roadmap

- `bn254` & `bls12-381` precompile / pairing acceleration
- `blake2b` (`BLAKE2F` precompile `0x09`)
- ARM64 (`sha3` / NEON) backends

## License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option.
