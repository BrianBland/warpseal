//! **warpseal** — High-throughput, zero-dependency public-input cryptography with runtime
//! x86-64 SIMD dispatch.
//!
//! # Security Model
//!
//! **WARNING: Variable-time by design.** Every primitive in this crate operates exclusively on
//! **public inputs** (signature verification/recovery, transaction sender recovery, precompiles,
//! state/trie hashing). Do **not** use these primitives on secret keys or private witness data.
//!
//! # Modules
//!
//! - [`secp256k1`]: Single-call BMI2+ADX `ecrecover` and 8-way / 16-way (2×8 interleaved)
//!   AVX-512 IFMA batched `ecrecover`, plus the EVM `0x01` precompile entry point.
//! - [`keccak`]: Single-shot AVX-512VL Keccak-256 and 8-way AVX-512F+VL+BW batched Keccak-256
//!   with sparse Round 0 and pruned Round 23.

pub(crate) mod safegcd;

pub mod ed25519;
pub mod keccak;
pub mod secp256k1;
pub mod secp256r1;
pub mod sha256;
