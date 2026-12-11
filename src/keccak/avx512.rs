//! Single-shot AVX-512F+VL Keccak-256 (`vpternlogq` + `vprolq`, 1 state lane per XMM register,
//! pruned final Round 23 for 256-bit output).

#![cfg(target_arch = "x86_64")]

use super::{KECCAK_PAD, KECCAK256_RATE, RC};
use core::{arch::x86_64::*, ptr};

#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn round<const PRUNE_ROW0: bool>(a: &mut [__m128i; 25], rc: u64) {
    let c0 = _mm_ternarylogic_epi64::<0x96>(
        _mm_xor_si128(a[0], a[5]),
        _mm_xor_si128(a[10], a[15]),
        a[20],
    );
    let c1 = _mm_ternarylogic_epi64::<0x96>(
        _mm_xor_si128(a[1], a[6]),
        _mm_xor_si128(a[11], a[16]),
        a[21],
    );
    let c2 = _mm_ternarylogic_epi64::<0x96>(
        _mm_xor_si128(a[2], a[7]),
        _mm_xor_si128(a[12], a[17]),
        a[22],
    );
    let c3 = _mm_ternarylogic_epi64::<0x96>(
        _mm_xor_si128(a[3], a[8]),
        _mm_xor_si128(a[13], a[18]),
        a[23],
    );
    let c4 = _mm_ternarylogic_epi64::<0x96>(
        _mm_xor_si128(a[4], a[9]),
        _mm_xor_si128(a[14], a[19]),
        a[24],
    );

    let d0 = _mm_xor_si128(c4, _mm_rol_epi64::<1>(c1));
    let d1 = _mm_xor_si128(c0, _mm_rol_epi64::<1>(c2));
    let d2 = _mm_xor_si128(c1, _mm_rol_epi64::<1>(c3));
    let d3 = _mm_xor_si128(c2, _mm_rol_epi64::<1>(c4));
    let d4 = _mm_xor_si128(c3, _mm_rol_epi64::<1>(c0));

    let b0 = _mm_xor_si128(a[0], d0);
    let b1 = _mm_rol_epi64::<44>(_mm_xor_si128(a[6], d1));
    let b2 = _mm_rol_epi64::<43>(_mm_xor_si128(a[12], d2));
    let b3 = _mm_rol_epi64::<21>(_mm_xor_si128(a[18], d3));
    let b4 = _mm_rol_epi64::<14>(_mm_xor_si128(a[24], d4));

    let e0 = _mm_xor_si128(
        _mm_ternarylogic_epi64::<0xd2>(b0, b1, b2),
        _mm_cvtsi64_si128(rc as i64),
    );
    let e1 = _mm_ternarylogic_epi64::<0xd2>(b1, b2, b3);
    let e2 = _mm_ternarylogic_epi64::<0xd2>(b2, b3, b4);
    let e3 = _mm_ternarylogic_epi64::<0xd2>(b3, b4, b0);

    if PRUNE_ROW0 {
        a[0] = e0;
        a[1] = e1;
        a[2] = e2;
        a[3] = e3;
        return;
    }

    let e4 = _mm_ternarylogic_epi64::<0xd2>(b4, b0, b1);

    let b5 = _mm_rol_epi64::<28>(_mm_xor_si128(a[3], d3));
    let b6 = _mm_rol_epi64::<20>(_mm_xor_si128(a[9], d4));
    let b7 = _mm_rol_epi64::<3>(_mm_xor_si128(a[10], d0));
    let b8 = _mm_rol_epi64::<45>(_mm_xor_si128(a[16], d1));
    let b9 = _mm_rol_epi64::<61>(_mm_xor_si128(a[22], d2));
    let e5 = _mm_ternarylogic_epi64::<0xd2>(b5, b6, b7);
    let e6 = _mm_ternarylogic_epi64::<0xd2>(b6, b7, b8);
    let e7 = _mm_ternarylogic_epi64::<0xd2>(b7, b8, b9);
    let e8 = _mm_ternarylogic_epi64::<0xd2>(b8, b9, b5);
    let e9 = _mm_ternarylogic_epi64::<0xd2>(b9, b5, b6);

    let b10 = _mm_rol_epi64::<1>(_mm_xor_si128(a[1], d1));
    let b11 = _mm_rol_epi64::<6>(_mm_xor_si128(a[7], d2));
    let b12 = _mm_rol_epi64::<25>(_mm_xor_si128(a[13], d3));
    let b13 = _mm_rol_epi64::<8>(_mm_xor_si128(a[19], d4));
    let b14 = _mm_rol_epi64::<18>(_mm_xor_si128(a[20], d0));
    let e10 = _mm_ternarylogic_epi64::<0xd2>(b10, b11, b12);
    let e11 = _mm_ternarylogic_epi64::<0xd2>(b11, b12, b13);
    let e12 = _mm_ternarylogic_epi64::<0xd2>(b12, b13, b14);
    let e13 = _mm_ternarylogic_epi64::<0xd2>(b13, b14, b10);
    let e14 = _mm_ternarylogic_epi64::<0xd2>(b14, b10, b11);

    let b15 = _mm_rol_epi64::<27>(_mm_xor_si128(a[4], d4));
    let b16 = _mm_rol_epi64::<36>(_mm_xor_si128(a[5], d0));
    let b17 = _mm_rol_epi64::<10>(_mm_xor_si128(a[11], d1));
    let b18 = _mm_rol_epi64::<15>(_mm_xor_si128(a[17], d2));
    let b19 = _mm_rol_epi64::<56>(_mm_xor_si128(a[23], d3));
    let e15 = _mm_ternarylogic_epi64::<0xd2>(b15, b16, b17);
    let e16 = _mm_ternarylogic_epi64::<0xd2>(b16, b17, b18);
    let e17 = _mm_ternarylogic_epi64::<0xd2>(b17, b18, b19);
    let e18 = _mm_ternarylogic_epi64::<0xd2>(b18, b19, b15);
    let e19 = _mm_ternarylogic_epi64::<0xd2>(b19, b15, b16);

    let b20 = _mm_rol_epi64::<62>(_mm_xor_si128(a[2], d2));
    let b21 = _mm_rol_epi64::<55>(_mm_xor_si128(a[8], d3));
    let b22 = _mm_rol_epi64::<39>(_mm_xor_si128(a[14], d4));
    let b23 = _mm_rol_epi64::<41>(_mm_xor_si128(a[15], d0));
    let b24 = _mm_rol_epi64::<2>(_mm_xor_si128(a[21], d1));
    let e20 = _mm_ternarylogic_epi64::<0xd2>(b20, b21, b22);
    let e21 = _mm_ternarylogic_epi64::<0xd2>(b21, b22, b23);
    let e22 = _mm_ternarylogic_epi64::<0xd2>(b22, b23, b24);
    let e23 = _mm_ternarylogic_epi64::<0xd2>(b23, b24, b20);
    let e24 = _mm_ternarylogic_epi64::<0xd2>(b24, b20, b21);

    *a = [
        e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, e16, e17, e18, e19,
        e20, e21, e22, e23, e24,
    ];
}

#[target_feature(enable = "avx512f,avx512vl")]
pub unsafe fn keccak_f1600_avx512vl(state: &mut [u64; 25]) {
    let mut a = core::array::from_fn(|i| _mm_cvtsi64_si128(state[i] as i64));
    for &rc in &RC {
        round::<false>(&mut a, rc);
    }
    for i in 0..25 {
        state[i] = _mm_cvtsi128_si64(a[i]) as u64;
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
pub unsafe fn keccak256_avx512vl(input: &[u8]) -> [u8; 32] {
    let mut a = [_mm_setzero_si128(); 25];
    let mut p = input.as_ptr();
    let mut rem = input.len();

    if rem == 32 {
        a[0] = _mm_cvtsi64_si128(ptr::read_unaligned(p.cast::<i64>()));
        a[1] = _mm_cvtsi64_si128(ptr::read_unaligned(p.add(8).cast::<i64>()));
        a[2] = _mm_cvtsi64_si128(ptr::read_unaligned(p.add(16).cast::<i64>()));
        a[3] = _mm_cvtsi64_si128(ptr::read_unaligned(p.add(24).cast::<i64>()));
        a[4] = _mm_cvtsi64_si128(KECCAK_PAD as i64);
        a[16] = _mm_cvtsi64_si128(0x8000_0000_0000_0000u64 as i64);
    } else if rem == 64 {
        for i in 0..8 {
            a[i] = _mm_cvtsi64_si128(ptr::read_unaligned(p.add(i * 8).cast::<i64>()));
        }
        a[8] = _mm_cvtsi64_si128(KECCAK_PAD as i64);
        a[16] = _mm_cvtsi64_si128(0x8000_0000_0000_0000u64 as i64);
    } else {
        while rem >= KECCAK256_RATE {
            for i in 0..17 {
                let w = ptr::read_unaligned(p.add(i * 8).cast::<u64>());
                a[i] = _mm_xor_si128(a[i], _mm_cvtsi64_si128(w as i64));
            }
            for &rc in &RC {
                round::<false>(&mut a, rc);
            }
            p = p.add(KECCAK256_RATE);
            rem -= KECCAK256_RATE;
        }

        let mut block = [0u8; KECCAK256_RATE];
        if rem > 0 {
            ptr::copy_nonoverlapping(p, block.as_mut_ptr(), rem);
        }
        block[rem] ^= KECCAK_PAD;
        block[KECCAK256_RATE - 1] ^= 0x80;

        for i in 0..17 {
            let w = ptr::read_unaligned(block.as_ptr().add(i * 8).cast::<u64>());
            a[i] = _mm_xor_si128(a[i], _mm_cvtsi64_si128(w as i64));
        }
    }

    for &rc in &RC[..23] {
        round::<false>(&mut a, rc);
    }
    round::<true>(&mut a, RC[23]);

    let mut out = [0u8; 32];
    for i in 0..4 {
        let w = _mm_cvtsi128_si64(a[i]) as u64;
        ptr::write_unaligned(out.as_mut_ptr().add(i * 8).cast::<u64>(), w);
    }
    out
}
