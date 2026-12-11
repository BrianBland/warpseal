//! High-throughput Keccak-256 (1-way AVX-512VL and 8-way AVX-512F+VL+BW) with automatic
//! runtime CPU feature dispatch and portable scalar fallback.

#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
mod avx512_x8;
mod scalar;

/// Keccak-256 sponge rate in bytes (`(1600 - 2*256) / 8 = 136`).
pub const KECCAK256_RATE: usize = 136;

/// Keccak-256 domain separation / padding byte (`0x01`, distinct from SHA3-256's `0x06`).
pub(crate) const KECCAK_PAD: u8 = 0x01;

pub(crate) const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Low-level Keccak-f[1600] permutation on a 25-lane state.
#[inline]
pub fn keccak_f1600(state: &mut [u64; 25]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
        {
            unsafe { avx512::keccak_f1600_avx512vl(state) };
            return;
        }
    }
    scalar::keccak_f1600(state);
}

/// Compute Keccak-256 of an arbitrary byte slice.
///
/// Dispatches at runtime to the 1-way AVX-512VL kernel (`vpternlogq` + `vprolq` + pruned
/// final round) when available, falling back to portable scalar.
#[inline]
pub fn keccak256(input: &[u8]) -> [u8; 32] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
        {
            return unsafe { avx512::keccak256_avx512vl(input) };
        }
    }
    scalar::keccak256(input)
}

/// Compute the 20-byte Ethereum address (`keccak256(pubkey)[12..32]`) for an uncompressed
/// 64-byte secp256k1 public key (`X || Y`).
#[inline]
pub fn keccak256_64_address(pubkey: &[u8; 64]) -> [u8; 20] {
    let h = keccak256(pubkey);
    let mut addr = [0u8; 20];
    addr.copy_from_slice(&h[12..32]);
    addr
}

/// Compute 8 independent Keccak-256 hashes of arbitrary-length slices in parallel.
///
/// Dispatches at runtime to the 8-way AVX-512F+VL+BW ZMM kernel when available.
#[inline]
pub fn keccak256_x8(inputs: &[&[u8]; 8]) -> [[u8; 32]; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return unsafe { avx512_x8::keccak256_x8_avx512(inputs) };
        }
    }
    core::array::from_fn(|i| scalar::keccak256(inputs[i]))
}

/// Compute 8 independent Keccak-256 hashes of equal fixed-length `N`-byte inputs in parallel.
///
/// For `N == 32` (Ethereum trie keys / storage slots), executes a specialized sparse Round 0
/// with unnormalized 8×32 vectorized transpose/store and pruned Round 23.
#[inline]
pub fn keccak256_fixed_x8<const N: usize>(inputs: &[[u8; N]; 8]) -> [[u8; 32]; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            if N == 32 {
                let ptrs = core::array::from_fn(|i| inputs[i].as_ptr());
                return unsafe { avx512_x8::keccak256_32b_x8_avx512(ptrs) };
            }
            let slices: [&[u8]; 8] = core::array::from_fn(|i| inputs[i].as_slice());
            return unsafe { avx512_x8::keccak256_x8_avx512(&slices) };
        }
    }
    core::array::from_fn(|i| scalar::keccak256(&inputs[i]))
}

/// Compute 8 Ethereum addresses (`keccak256(pubkey)[12..32]`) from 8 uncompressed 64-byte
/// public keys in a single 8-way AVX-512 permutation.
#[inline]
pub fn keccak256_64_x8_addresses(pubkeys: &[[u8; 64]; 8]) -> [[u8; 20]; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
        {
            return unsafe { avx512_x8::keccak256_64_x8_addresses_avx512(pubkeys) };
        }
    }
    core::array::from_fn(|i| keccak256_64_address(&pubkeys[i]))
}

/// Hash a slice of inputs into `out` in chunks of 8 using 8-way AVX-512 batching.
pub fn keccak256_batch<T: AsRef<[u8]>>(inputs: &[T], out: &mut [[u8; 32]]) {
    assert_eq!(inputs.len(), out.len(), "inputs and out lengths must match");
    let n = inputs.len();
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 4
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            while i + 8 <= n {
                let batch: [&[u8]; 8] = core::array::from_fn(|k| inputs[i + k].as_ref());
                let res = unsafe { avx512_x8::keccak256_x8_avx512(&batch) };
                out[i..i + 8].copy_from_slice(&res);
                i += 8;
            }
            if n - i >= 4 {
                let rem = n - i;
                let batch: [&[u8]; 8] =
                    core::array::from_fn(|k| inputs[i + k.min(rem - 1)].as_ref());
                let res = unsafe { avx512_x8::keccak256_x8_avx512(&batch) };
                out[i..n].copy_from_slice(&res[..rem]);
                return;
            }
        }
    }
    while i < n {
        out[i] = keccak256(inputs[i].as_ref());
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngCore, SeedableRng, rngs::StdRng};
    use tiny_keccak::{Hasher, Keccak};

    fn ref_keccak256(data: &[u8]) -> [u8; 32] {
        let mut h = Keccak::v256();
        let mut out = [0u8; 32];
        h.update(data);
        h.finalize(&mut out);
        out
    }

    #[test]
    fn keccak256_all_lengths_vs_tiny_keccak() {
        let mut rng = StdRng::seed_from_u64(0x5741_5250_5345_414C);
        let mut buf = vec![0u8; 1024];
        rng.fill_bytes(&mut buf);

        // Exhaustively test every length 0..=420 (covers empty, 32B, 64B, 135B, 136B, 137B,
        // 271B, 272B, 273B, 320B, 408B, etc.)
        for len in 0..=420 {
            let expected = ref_keccak256(&buf[..len]);
            assert_eq!(scalar::keccak256(&buf[..len]), expected, "scalar len={len}");
            assert_eq!(keccak256(&buf[..len]), expected, "dispatch len={len}");
        }
    }

    #[test]
    fn keccak256_x8_fixed_and_variable_vs_tiny_keccak() {
        let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF_CAFE_BABE);

        // 32-byte fixed fast path
        let mut inputs32 = [[0u8; 32]; 8];
        for x in &mut inputs32 {
            rng.fill_bytes(x);
        }
        let got32 = keccak256_fixed_x8(&inputs32);
        for i in 0..8 {
            assert_eq!(got32[i], ref_keccak256(&inputs32[i]), "32b lane {i}");
        }

        // 64-byte address fast path
        let mut pubkeys = [[0u8; 64]; 8];
        for pk in &mut pubkeys {
            rng.fill_bytes(pk);
        }
        let addrs = keccak256_64_x8_addresses(&pubkeys);
        for i in 0..8 {
            let expected = ref_keccak256(&pubkeys[i]);
            assert_eq!(addrs[i], expected[12..32], "addr64 lane {i}");
        }

        // Variable heterogeneous lengths spanning 0..500 bytes including exact rate boundaries
        let lens = [0usize, 1, 32, 64, 135, 136, 137, 409];
        let vecs: Vec<Vec<u8>> = lens
            .iter()
            .map(|&l| {
                let mut v = vec![0u8; l];
                rng.fill_bytes(&mut v);
                v
            })
            .collect();
        let slices: [&[u8]; 8] = core::array::from_fn(|i| vecs[i].as_slice());
        let got_var = keccak256_x8(&slices);
        for i in 0..8 {
            assert_eq!(got_var[i], ref_keccak256(slices[i]), "var lane {i} len={}", lens[i]);
        }

        // Batch slice helper across non-multiples of 8
        for count in [0usize, 1, 3, 4, 7, 8, 9, 13, 16, 19] {
            let items: Vec<Vec<u8>> = (0..count)
                .map(|k| {
                    let mut v = vec![0u8; (k * 37) % 300];
                    rng.fill_bytes(&mut v);
                    v
                })
                .collect();
            let mut out = vec![[0u8; 32]; count];
            keccak256_batch(&items, &mut out);
            for k in 0..count {
                assert_eq!(out[k], ref_keccak256(&items[k]), "batch count={count} idx={k}");
            }
        }
    }
}
