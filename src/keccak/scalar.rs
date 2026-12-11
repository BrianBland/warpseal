//! Portable scalar Keccak-f[1600] and Keccak-256.

use super::{KECCAK_PAD, KECCAK256_RATE, RC};

const RHO: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

const PI: [usize; 25] = [
    0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4,
];

#[inline]
pub fn keccak_f1600(a: &mut [u64; 25]) {
    let mut b = [0u64; 25];
    for &rc in &RC {
        let c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
        let c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
        let c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
        let c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
        let c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];

        let d = [
            c4 ^ c1.rotate_left(1),
            c0 ^ c2.rotate_left(1),
            c1 ^ c3.rotate_left(1),
            c2 ^ c4.rotate_left(1),
            c3 ^ c0.rotate_left(1),
        ];

        for i in 0..25 {
            b[PI[i]] = (a[i] ^ d[i % 5]).rotate_left(RHO[i]);
        }

        for y in (0..25).step_by(5) {
            let t0 = b[y];
            let t1 = b[y + 1];
            let t2 = b[y + 2];
            let t3 = b[y + 3];
            let t4 = b[y + 4];
            a[y] = t0 ^ ((!t1) & t2);
            a[y + 1] = t1 ^ ((!t2) & t3);
            a[y + 2] = t2 ^ ((!t3) & t4);
            a[y + 3] = t3 ^ ((!t4) & t0);
            a[y + 4] = t4 ^ ((!t0) & t1);
        }

        a[0] ^= rc;
    }
}

#[inline]
pub fn keccak256(mut input: &[u8]) -> [u8; 32] {
    let mut st = [0u64; 25];
    while input.len() >= KECCAK256_RATE {
        for (i, chunk) in input[..KECCAK256_RATE].chunks_exact(8).enumerate() {
            st[i] ^= u64::from_le_bytes(chunk.try_into().unwrap());
        }
        keccak_f1600(&mut st);
        input = &input[KECCAK256_RATE..];
    }

    let mut block = [0u8; KECCAK256_RATE];
    block[..input.len()].copy_from_slice(input);
    block[input.len()] ^= KECCAK_PAD;
    block[KECCAK256_RATE - 1] ^= 0x80;
    for (i, chunk) in block.chunks_exact(8).enumerate() {
        st[i] ^= u64::from_le_bytes(chunk.try_into().unwrap());
    }
    keccak_f1600(&mut st);

    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&st[i].to_le_bytes());
    }
    out
}
