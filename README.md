<p align="center">
  <img src="assets/logo.png" alt="warpseal" width="220">
</p>

<h1 align="center">warpseal</h1>

<p align="center">
  Zero-dependency, high-throughput <strong>public-input</strong> cryptography in Rust with runtime x86-64 SIMD dispatch.
</p>

- **Zero runtime dependencies**: pure Rust + inline assembly, no C toolchain.
- **Batched `secp256k1` `ecrecover` at `3.06 µs/sig` (1T) / `2.26M sig/s` (16T)**: **7.5×** faster than Bitcoin Core `secp256k1` C (`23.01 µs`), **32×** faster than Parity `libsecp256k1`, and **36×** faster than `k256`.
- **Single-call `ecrecover` at `17.69 µs` native (`19.03 µs` `x86-64-v3`)**: **1.2×–1.3×** faster than `secp256k1` C.
- **Keccak-256 (32B) at `18.7 ns/hash` 8-way (`53.6M/s`) and `147.6 ns/hash` 1-way**: **10.7×–13.9×** faster 8-way and **1.35×–1.76×** faster 1-way than `keccak-asm 0.1.9`.
- **Portable runtime dispatch**: standard `-C target-cpu=x86-64-v3` binaries automatically dispatch BMI2+ADX, AVX-512VL, and AVX-512 IFMA, with portable fallbacks on ARM64 and older x86-64 CPUs.

> **Variable-time public inputs only.** Do not pass secret keys, private nonces, or confidential witness data to `warpseal`.

---

## Benchmarks

Measured on **AMD Ryzen AI MAX+ 395 (Zen 5, 16c/32t)** against `secp256k1 0.33.1` (Bitcoin Core C), `libsecp256k1 0.7.2` (Parity pure Rust), `k256 0.13.4` (RustCrypto CT), `keccak-asm 0.1.9`, `sha3 0.10.9`, and `tiny-keccak 2.0.2`. Single-core runs pinned with `taskset -c 2`.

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

Reproduce:

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo run --release --example bench
```

---

## Quick Start

```rust
use warpseal::keccak::{keccak256, keccak256_fixed_x8};
use warpseal::secp256k1::{ecrecover_address, ecrecover_batch, ecrecover_precompile};

// Single-call ecrecover (compact 64-byte r || s signature, recid in 0..=3)
let addr: Option<[u8; 20]> = ecrecover_address(&msg_hash, &sig64, recid);

// Arbitrary-length batch (auto-dispatches 16-way -> 8-way IFMA -> 1-way)
let mut out = vec![None; msgs.len()];
ecrecover_batch(&msgs, &sigs, &recids, &mut out);

// Direct EVM 0x01 precompile ABI (128-byte padded hash || v || r || s -> 32-byte word)
let precompile_out: Option<[u8; 32]> = ecrecover_precompile(&evm_input);

// Keccak-256 (1-way AVX-512VL and 8-way AVX-512 ZMM)
let digest: [u8; 32] = keccak256(b"hello warpseal");
let digests: [[u8; 32]; 8] = keccak256_fixed_x8(&eight_32byte_keys);
```

---

## Architecture

```text
src/
├── lib.rs                 # Public exports & security model
├── keccak/
│   ├── mod.rs             # Runtime dispatch (keccak256, keccak256_x8, keccak256_fixed_x8, keccak256_batch)
│   ├── scalar.rs          # Portable scalar Keccak-f[1600]
│   ├── avx512.rs          # 1-way AVX-512VL (vpternlogq + vprolq + pruned Round 23)
│   └── avx512_x8.rs       # 8-way AVX-512 ZMM (sparse Round 0 for 32B, fused 64B address path)
└── secp256k1/
    ├── mod.rs             # Public API, EVM 0x01 precompile, differential & edge-case tests
    ├── field.rs           # 4x64 F_p arithmetic with runtime BMI2+ADX assembly dispatch
    ├── scalar.rs          # 4x64 scalar mod n & GLV endomorphism split
    ├── safegcd.rs         # divsteps-62 SafeGCD modular inverse (mod p and mod n)
    ├── ecmul.rs           # 1-way GLV 4-stream Strauss-Shamir wNAF with co-Z R table
    ├── ifma_8x.rs         # 8-way AVX-512 IFMA (5x52 limbs) batched recovery
    └── ifma_16x.rs        # 16-way (2x8 interleaved) AVX-512 IFMA, branchless select/gather/Booth
```

## Verification

`cargo test --release` checks `warpseal` bit-for-bit against `secp256k1 0.33` and `tiny-keccak 2.0`:
- 4,000+ differential `ecrecover` vectors (1-way, precompile `0x01`, 8-way, 16-way, mixed valid/invalid).
- 27+ edge cases across batch boundaries (`0..=33`): zero/overflow `r` & `s`, `recid ∈ {0..3, 4, 255}`, `r = p - n`, quadratic non-residues, high-`s`, `Q = O` (infinity), and `Q = 2G` (`h == 0` doubling collision).
- Exhaustive Keccak-256 lengths `0..=420` bytes + heterogeneous 8-way batches across 136-byte rate boundaries.

## Roadmap

- `secp256r1` (`P256VERIFY` / RIP-7212 / EIP-7951) single-call & 16-way AVX-512 IFMA batching
- `bn254` & `bls12-381` verification / precompile acceleration
- ARM64 (`sha3` / NEON) backends

## License

Dual-licensed under **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option.
