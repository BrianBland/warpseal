//! 16-way (`2 x 8` interleaved `zmm`) AVX-512 IFMA batched `ecrecover`.
//!
//! Interleaves two independent 8-way `Fe8` (`zmm`) streams inside `sqrt`, `dbl_n`, `add_affine`,
//! and `build_r_table` so Zen 5's 448-entry ROB and dual 512-bit IFMA execution pipes stay
//! saturated with zero latency bubbles, combined with `w_R = 5` (26 windows) + `w_G = 12`
//! (11 windows) and 16-way Montgomery batch inversion (1 SafeGCD per 16 signatures).

#![cfg(target_arch = "x86_64")]
#![allow(unsafe_op_in_unsafe_fn)]

use crate::keccak::keccak256_64_x8_addresses;
use core::arch::x86_64::*;

use super::{
    ecmul::ecrecover_address,
    field::{BETA, Fe, P},
    ifma_8x::Fe8,
    safegcd::{invert_mod_n, invert_mod_p},
    scalar::{N, P_MINUS_N, Scalar, SignedHalf},
    table::{G_12BIT_52, G_12BIT_BETA_X52},
};

const M52: u64 = (1u64 << 52) - 1;

#[inline(always)]
const fn fe_to_52(w: [u64; 4]) -> [u64; 5] {
    [
        w[0] & M52,
        ((w[0] >> 52) | (w[1] << 12)) & M52,
        ((w[1] >> 40) | (w[2] << 24)) & M52,
        ((w[2] >> 28) | (w[3] << 36)) & M52,
        w[3] >> 16,
    ]
}

const BETA_52: [u64; 5] = fe_to_52(BETA.0);

#[inline(never)]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
unsafe fn fe16_mul_out(a: &Fe16, b: &Fe16, out: *mut Fe16) {
    let r0 = a.0.mul_inline(b.0);
    let r1 = a.1.mul_inline(b.1);
    (*out).0 = r0;
    (*out).1 = r1;
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
unsafe fn fe16_sqr_out(a: &Fe16, out: *mut Fe16) {
    let r0 = a.0.sqr_inline();
    let r1 = a.1.sqr_inline();
    (*out).0 = r0;
    (*out).1 = r1;
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
unsafe fn fe16_sqr_n_inplace(a: &mut Fe16, n: u32) {
    let mut a0 = a.0;
    let mut a1 = a.1;
    for _ in 0..n {
        a0 = a0.sqr_inline();
        a1 = a1.sqr_inline();
    }
    a.0 = a0;
    a.1 = a1;
}

/// 16 independent secp256k1 field elements as two independent 8-way `Fe8` (`zmm`) streams.
#[derive(Clone, Copy)]
pub struct Fe16(pub Fe8, pub Fe8);

impl Fe16 {
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn zero() -> Self {
        Self(Fe8::zero(), Fe8::zero())
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn one() -> Self {
        Self(Fe8::one(), Fe8::one())
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn splat(v: [u64; 5]) -> Self {
        let s = Fe8::splat(v);
        Self(s, s)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn from_fes(vals: &[Fe; 16]) -> Self {
        Self(
            Fe8::from_fes(vals[0..8].try_into().unwrap()),
            Fe8::from_fes(vals[8..16].try_into().unwrap()),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn to_fes(self) -> [Fe; 16] {
        let lo = self.0.to_fes();
        let hi = self.1.to_fes();
        [
            lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
            hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn select(self, mask: u16, other: Self) -> Self {
        Self(
            self.0.select(mask as u8, other.0),
            self.1.select((mask >> 8) as u8, other.1),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn add(self, rhs: Self) -> Self {
        Self(self.0.add(rhs.0), self.1.add(rhs.1))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sub(self, rhs: Self) -> Self {
        Self(self.0.sub(rhs.0), self.1.sub(rhs.1))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sub_shl<const S: u32>(self, rhs: Self) -> Self {
        Self(self.0.sub_shl::<S>(rhs.0), self.1.sub_shl::<S>(rhs.1))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sub_sub_dbl(self, a: Self, b: Self) -> Self {
        Self(self.0.sub_sub_dbl(a.0, b.0), self.1.sub_sub_dbl(a.1, b.1))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sub_sub(self, a: Self, b: Self) -> Self {
        Self(self.0.sub_sub(a.0, b.0), self.1.sub_sub(a.1, b.1))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn dbl(self) -> Self {
        Self(self.0.dbl(), self.1.dbl())
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn shl<const S: u32>(self) -> Self {
        Self(self.0.shl::<S>(), self.1.shl::<S>())
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn mul3(self) -> Self {
        Self(self.0.mul3(), self.1.mul3())
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn neg(self) -> Self {
        Self(self.0.neg(), self.1.neg())
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn mul_ref(&self, rhs: &Self) -> Self {
        let mut out = core::mem::MaybeUninit::<Fe16>::uninit();
        fe16_mul_out(self, rhs, out.as_mut_ptr());
        out.assume_init()
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sqr_ref(&self) -> Self {
        let mut out = core::mem::MaybeUninit::<Fe16>::uninit();
        fe16_sqr_out(self, out.as_mut_ptr());
        out.assume_init()
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn mul(self, rhs: Self) -> Self {
        self.mul_ref(&rhs)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sqr(self) -> Self {
        self.sqr_ref()
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn maybe_zero_mask(self) -> u16 {
        (self.0.maybe_zero_mask() as u16) | ((self.1.maybe_zero_mask() as u16) << 8)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sqr_n(mut self, n: u32) -> Self {
        fe16_sqr_n_inplace(&mut self, n);
        self
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    pub unsafe fn sqrt_x16(self) -> Self {
        let x2 = self.sqr().mul(self);
        let x3 = x2.sqr().mul(self);
        let x6 = x3.sqr_n(3).mul(x3);
        let x9 = x6.sqr_n(3).mul(x3);
        let x11 = x9.sqr_n(2).mul(x2);
        let x22 = x11.sqr_n(11).mul(x11);
        let x44 = x22.sqr_n(22).mul(x22);
        let x88 = x44.sqr_n(44).mul(x44);
        let x176 = x88.sqr_n(88).mul(x88);
        let x220 = x176.sqr_n(44).mul(x44);
        let x223 = x220.sqr_n(3).mul(x3);
        x223.sqr_n(23).mul(x22).sqr_n(6).mul(x2).sqr_n(2)
    }
}

#[inline(always)]
fn booth_recode<const W: usize, const NW: usize>(half: SignedHalf) -> [i16; NW] {
    let half_w = 1u64 << (W - 1);
    let full_w = 1i32 << W;
    let mask = (1u64 << W) - 1;
    let m = half.mag;
    let mut out = [0i16; NW];
    let mut carry = 0u64;
    for j in 0..NW {
        let bit = j * W;
        let word = bit >> 6;
        let sh = bit & 63;
        let lo = if word < 3 { m[word] >> sh } else { 0 };
        let hi = if sh > 0 && word + 1 < 3 {
            m[word + 1] << (64 - sh)
        } else {
            0
        };
        let raw = ((lo | hi) & mask) + carry;
        let gt = (raw > half_w) as u64;
        let d = (raw as i32) - ((gt as i32) * full_w);
        carry = gt;
        let neg_m = if half.neg { -1i32 } else { 1i32 };
        out[j] = (d * neg_m) as i16;
    }
    debug_assert_eq!(carry, 0);
    out
}

#[derive(Clone, Copy)]
struct Jac16 {
    x: Fe16,
    y: Fe16,
    z: Fe16,
    inf_mask: u16,
}

impl Jac16 {
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    unsafe fn identity() -> Self {
        Self {
            x: Fe16::zero(),
            y: Fe16::one(),
            z: Fe16::zero(),
            inf_mask: 0xFFFF,
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    unsafe fn dbl_n(&mut self, count: u32) {
        if self.inf_mask == 0xFFFF {
            return;
        }
        let mut yz = core::mem::MaybeUninit::<Fe16>::uninit();
        let mut s = core::mem::MaybeUninit::<Fe16>::uninit();
        let mut xx = core::mem::MaybeUninit::<Fe16>::uninit();
        let mut xs = core::mem::MaybeUninit::<Fe16>::uninit();
        let mut m2 = core::mem::MaybeUninit::<Fe16>::uninit();
        let mut s2 = core::mem::MaybeUninit::<Fe16>::uninit();
        let mut md = core::mem::MaybeUninit::<Fe16>::uninit();
        for _ in 0..count {
            fe16_mul_out(&self.y, &self.z, yz.as_mut_ptr());
            fe16_sqr_out(&self.y, s.as_mut_ptr());
            fe16_sqr_out(&self.x, xx.as_mut_ptr());
            let m = xx.assume_init_ref().mul3();
            fe16_mul_out(&self.x, s.assume_init_ref(), xs.as_mut_ptr());
            let xs_val = *xs.assume_init_ref();
            fe16_sqr_out(&m, m2.as_mut_ptr());
            fe16_sqr_out(s.assume_init_ref(), s2.as_mut_ptr());
            let x3 = m2.assume_init_ref().sub_shl::<3>(xs_val);
            let diff = xs_val.shl::<2>().sub(x3);
            fe16_mul_out(&m, &diff, md.as_mut_ptr());
            self.x = x3;
            self.y = md.assume_init_ref().sub_shl::<3>(*s2.assume_init_ref());
            self.z = yz.assume_init_ref().dbl();
        }
    }

    /// Masked 16-way mixed addition (`madd-2007-bl`: 7M + 4S — throughput-optimal for 16-way!).
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    unsafe fn add_affine_masked(&mut self, bx: &Fe16, by: &Fe16, active_mask: u16) -> u16 {
        if active_mask == 0 {
            return 0;
        }
        let init_mask = active_mask & self.inf_mask;
        let add_mask = active_mask & !self.inf_mask;

        let mut collision_mask = 0u16;
        if add_mask != 0 {
            let mut z1z1 = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut u2 = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut byz = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut s2 = core::mem::MaybeUninit::<Fe16>::uninit();
            fe16_sqr_out(&self.z, z1z1.as_mut_ptr());
            fe16_mul_out(bx, z1z1.assume_init_ref(), u2.as_mut_ptr());
            fe16_mul_out(by, &self.z, byz.as_mut_ptr());
            fe16_mul_out(byz.assume_init_ref(), z1z1.assume_init_ref(), s2.as_mut_ptr());
            let h = u2.assume_init_ref().sub(self.x);
            let r = s2.assume_init_ref().sub(self.y);

            let maybe_zero = h.maybe_zero_mask() & add_mask;
            if maybe_zero != 0 {
                let h_fes = h.to_fes();
                for lane in 0..16 {
                    if ((maybe_zero >> lane) & 1) != 0 && h_fes[lane].is_zero_weak() {
                        collision_mask |= 1u16 << lane;
                    }
                }
            }

            let mut hh = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut j = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut v = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut r2sq = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut t1 = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut t2 = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut zph_sq = core::mem::MaybeUninit::<Fe16>::uninit();
            fe16_sqr_out(&h, hh.as_mut_ptr());
            let i = hh.assume_init_ref().shl::<2>();
            fe16_mul_out(&h, &i, j.as_mut_ptr());
            let r2 = r.dbl();
            fe16_mul_out(&self.x, &i, v.as_mut_ptr());
            fe16_sqr_out(&r2, r2sq.as_mut_ptr());
            let x3 = r2sq.assume_init_ref().sub_sub_dbl(*j.assume_init_ref(), *v.assume_init_ref());
            let vx3 = v.assume_init_ref().sub(x3);
            fe16_mul_out(&r2, &vx3, t1.as_mut_ptr());
            fe16_mul_out(&self.y, j.assume_init_ref(), t2.as_mut_ptr());
            let y3 = t1.assume_init_ref().sub_shl::<1>(*t2.assume_init_ref());
            let zph = self.z.add(h);
            fe16_sqr_out(&zph, zph_sq.as_mut_ptr());
            let z3 = zph_sq.assume_init_ref().sub_sub(*z1z1.assume_init_ref(), *hh.assume_init_ref());

            let write_mask = add_mask & !collision_mask;
            self.x = self.x.select(write_mask, x3);
            self.y = self.y.select(write_mask, y3);
            self.z = self.z.select(write_mask, z3);
        }

        if init_mask != 0 {
            self.x = self.x.select(init_mask, *bx);
            self.y = self.y.select(init_mask, *by);
            self.z = self.z.select(init_mask, Fe16::one());
            self.inf_mask &= !init_mask;
        }
        collision_mask
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
    unsafe fn add_affine_global_z_masked(
        &mut self,
        bx: &Fe16,
        by: &Fe16,
        gz: &Fe16,
        gz2: &Fe16,
        gz3: &Fe16,
        active_mask: u16,
    ) -> u16 {
        if active_mask == 0 {
            return 0;
        }
        let init_mask = active_mask & self.inf_mask;
        let add_mask = active_mask & !self.inf_mask;

        let mut collision_mask = 0u16;
        if add_mask != 0 {
            let mut az = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut z1z1 = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut u2 = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut byaz = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut s2 = core::mem::MaybeUninit::<Fe16>::uninit();
            fe16_mul_out(&self.z, gz, az.as_mut_ptr());
            fe16_sqr_out(az.assume_init_ref(), z1z1.as_mut_ptr());
            fe16_mul_out(bx, z1z1.assume_init_ref(), u2.as_mut_ptr());
            fe16_mul_out(by, az.assume_init_ref(), byaz.as_mut_ptr());
            fe16_mul_out(byaz.assume_init_ref(), z1z1.assume_init_ref(), s2.as_mut_ptr());
            let h = u2.assume_init_ref().sub(self.x);
            let r = s2.assume_init_ref().sub(self.y);

            let maybe_zero = h.maybe_zero_mask() & add_mask;
            if maybe_zero != 0 {
                let h_fes = h.to_fes();
                for lane in 0..16 {
                    if ((maybe_zero >> lane) & 1) != 0 && h_fes[lane].is_zero_weak() {
                        collision_mask |= 1u16 << lane;
                    }
                }
            }

            let mut hh = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut hhh = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut v = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut rsq = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut t1 = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut t2 = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut z3 = core::mem::MaybeUninit::<Fe16>::uninit();
            fe16_sqr_out(&h, hh.as_mut_ptr());
            fe16_mul_out(&h, hh.assume_init_ref(), hhh.as_mut_ptr());
            fe16_mul_out(&self.x, hh.assume_init_ref(), v.as_mut_ptr());
            fe16_sqr_out(&r, rsq.as_mut_ptr());
            let x3 = rsq.assume_init_ref().sub_sub_dbl(*hhh.assume_init_ref(), *v.assume_init_ref());
            let vx3 = v.assume_init_ref().sub(x3);
            fe16_mul_out(&r, &vx3, t1.as_mut_ptr());
            fe16_mul_out(&self.y, hhh.assume_init_ref(), t2.as_mut_ptr());
            let y3 = t1.assume_init_ref().sub(*t2.assume_init_ref());
            fe16_mul_out(&self.z, &h, z3.as_mut_ptr());

            let write_mask = add_mask & !collision_mask;
            self.x = self.x.select(write_mask, x3);
            self.y = self.y.select(write_mask, y3);
            self.z = self.z.select(write_mask, *z3.assume_init_ref());
        }

        if init_mask != 0 {
            let mut ix = core::mem::MaybeUninit::<Fe16>::uninit();
            let mut iy = core::mem::MaybeUninit::<Fe16>::uninit();
            fe16_mul_out(bx, gz2, ix.as_mut_ptr());
            fe16_mul_out(by, gz3, iy.as_mut_ptr());
            self.x = self.x.select(init_mask, *ix.assume_init_ref());
            self.y = self.y.select(init_mask, *iy.assume_init_ref());
            self.z = self.z.select(init_mask, Fe16::one());
            self.inf_mask &= !init_mask;
        }
        collision_mask
    }
}

/// Build 16-way co-Z table `[1R, 2R, ..., 16R]` (for `w_R = 5`, 26 windows!) in shared `global_z` frame.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
unsafe fn build_r_table_x16(rx: Fe16, ry: Fe16) -> ([Fe16; 16], [Fe16; 16], [Fe16; 16], Fe16) {
    let mut tx = [Fe16::zero(); 16];
    let mut ty = [Fe16::zero(); 16];
    let mut ratios = [Fe16::one(); 16];

    let xx = rx.sqr();
    let yy = ry.sqr();
    let m = xx.mul3();
    let t = rx.mul(yy).shl::<2>();
    let yyyy8 = yy.sqr().shl::<3>();
    let x2 = m.sqr().sub(t.dbl());
    let y2 = m.mul(t.sub(x2)).sub(yyyy8);

    tx[0] = t;
    ty[0] = yyyy8;
    tx[1] = x2;
    ty[1] = y2;

    let mut step_x = t;
    let mut step_y = yyyy8;
    let mut cur_x = x2;
    let mut cur_y = y2;

    for idx in 2..16 {
        let h = step_x.sub(cur_x);
        let rv = step_y.sub(cur_y);
        let hh = h.sqr();
        let hhh = h.mul(hh);
        let v = cur_x.mul(hh);
        let nx = rv.sqr().sub(hhh).sub(v.dbl());
        let ny = rv.mul(v.sub(nx)).sub(cur_y.mul(hhh));
        if idx + 1 < 16 {
            step_x = v.add(hhh);
            step_y = step_y.mul(hhh);
        }
        cur_x = nx;
        cur_y = ny;
        tx[idx] = nx;
        ty[idx] = ny;
        ratios[idx] = h;
    }

    let mut scale = Fe16::one();
    for idx in (0..15).rev() {
        if idx >= 1 {
            scale = scale.mul(ratios[idx + 1]);
        }
        let s2 = scale.sqr();
        let s3 = s2.mul(scale);
        tx[idx] = tx[idx].mul(s2);
        ty[idx] = ty[idx].mul(s3);
    }

    let beta = Fe16::splat(BETA_52);
    let mut tx_lam = [Fe16::zero(); 16];
    for idx in 0..16 {
        tx_lam[idx] = tx[idx].mul(beta);
    }

    let global_z = ry.dbl().mul(scale);
    (tx, tx_lam, ty, global_z)
}

/// 100% branchless AVX-512 masked table select across `[1R..16R]` (zero branch mispredictions!).
#[inline]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
unsafe fn select_r16_x16(
    tx: &[Fe16; 16],
    ty: &[Fe16; 16],
    digits: &[i16; 16],
) -> (Fe16, Fe16, u16) {
    let z = _mm512_setzero_si512();
    let d_lo = _mm_loadu_si128(digits.as_ptr() as *const __m128i);
    let d_hi = _mm_loadu_si128(digits.as_ptr().add(8) as *const __m128i);
    let s_lo = _mm512_cvtepi16_epi64(d_lo);
    let s_hi = _mm512_cvtepi16_epi64(d_hi);
    let active_lo = _mm512_cmpneq_epi64_mask(s_lo, z);
    let active_hi = _mm512_cmpneq_epi64_mask(s_hi, z);
    let active = (active_lo as u16) | ((active_hi as u16) << 8);
    if active == 0 {
        return (Fe16::zero(), Fe16::zero(), 0);
    }
    let neg_lo = _mm512_cmplt_epi64_mask(s_lo, z);
    let neg_hi = _mm512_cmplt_epi64_mask(s_hi, z);
    let neg_mask = (neg_lo as u16) | ((neg_hi as u16) << 8);
    let abs_lo = _mm512_abs_epi64(s_lo);
    let abs_hi = _mm512_abs_epi64(s_hi);

    let mut bx = tx[0];
    let mut by = ty[0];
    for idx in 1..16usize {
        let tgt = _mm512_set1_epi64((idx + 1) as i64);
        let m_lo = _mm512_cmpeq_epi64_mask(abs_lo, tgt);
        let m_hi = _mm512_cmpeq_epi64_mask(abs_hi, tgt);
        bx.0 = bx.0.select(m_lo, tx[idx].0);
        by.0 = by.0.select(m_lo, ty[idx].0);
        bx.1 = bx.1.select(m_hi, tx[idx].1);
        by.1 = by.1.select(m_hi, ty[idx].1);
    }
    by = by.select(neg_mask, by.neg());
    (bx, by, active)
}

/// 100% branchless AVX-512 `vpgatherqq` from `G_12BIT_52` (+ `G_12BIT_BETA_X52`) with zero scalar loops!
#[inline]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
unsafe fn gather_g12_half(digits: &[i16; 8], apply_beta: bool) -> (Fe8, Fe8, u8) {
    let z = _mm512_setzero_si512();
    let d_v = _mm_loadu_si128(digits.as_ptr() as *const __m128i);
    let s_v = _mm512_cvtepi16_epi64(d_v);
    let active = _mm512_cmpneq_epi64_mask(s_v, z);
    if active == 0 {
        return (Fe8::zero(), Fe8::zero(), 0);
    }
    let neg_mask = _mm512_cmplt_epi64_mask(s_v, z);
    let mag = _mm512_abs_epi64(s_v);
    let idx_m1 = _mm512_sub_epi64(mag, _mm512_set1_epi64(1));
    // idx5 = (mag - 1) * 5, idx10 = (mag - 1) * 10
    let idx5 = _mm512_add_epi64(_mm512_slli_epi64::<2>(idx_m1), idx_m1);
    let idx10 = _mm512_slli_epi64::<1>(idx5);

    let base = G_12BIT_52.0.as_ptr() as *const i64;
    let bx = if apply_beta {
        let b_base = G_12BIT_BETA_X52.0.as_ptr() as *const i64;
        Fe8([
            _mm512_mask_i64gather_epi64::<8>(z, active, idx5, b_base.add(0)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx5, b_base.add(1)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx5, b_base.add(2)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx5, b_base.add(3)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx5, b_base.add(4)),
        ])
    } else {
        Fe8([
            _mm512_mask_i64gather_epi64::<8>(z, active, idx10, base.add(0)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx10, base.add(1)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx10, base.add(2)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx10, base.add(3)),
            _mm512_mask_i64gather_epi64::<8>(z, active, idx10, base.add(4)),
        ])
    };
    let mut by = Fe8([
        _mm512_mask_i64gather_epi64::<8>(z, active, idx10, base.add(5)),
        _mm512_mask_i64gather_epi64::<8>(z, active, idx10, base.add(6)),
        _mm512_mask_i64gather_epi64::<8>(z, active, idx10, base.add(7)),
        _mm512_mask_i64gather_epi64::<8>(z, active, idx10, base.add(8)),
        _mm512_mask_i64gather_epi64::<8>(z, active, idx10, base.add(9)),
    ]);
    by = by.select(neg_mask, by.neg());
    (bx, by, active)
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
unsafe fn gather_g12_x16(digits: &[i16; 16], apply_beta: bool) -> (Fe16, Fe16, u16) {
    let (bx0, by0, m0) = gather_g12_half(digits[0..8].try_into().unwrap(), apply_beta);
    let (bx1, by1, m1) = gather_g12_half(digits[8..16].try_into().unwrap(), apply_beta);
    (Fe16(bx0, bx1), Fe16(by0, by1), (m0 as u16) | ((m1 as u16) << 8))
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
unsafe fn prefetch_g12_window_gen<const NGW: usize>(
    g1_w: &[[i16; NGW]; 16],
    g2_w: &[[i16; NGW]; 16],
    w: usize,
) {
    let base = G_12BIT_52.0.as_ptr();
    let b_base = G_12BIT_BETA_X52.0.as_ptr();
    for lane in 0..16 {
        let d1 = g1_w[lane][w];
        if d1 != 0 {
            let p = base.add(d1.unsigned_abs() as usize - 1) as *const i8;
            _mm_prefetch::<_MM_HINT_T0>(p);
            _mm_prefetch::<_MM_HINT_T0>(p.add(64));
        }
        let d2 = g2_w[lane][w];
        if d2 != 0 {
            let idx = d2.unsigned_abs() as usize - 1;
            let p = base.add(idx) as *const i8;
            _mm_prefetch::<_MM_HINT_T0>(p.add(40)); // y limbs
            let bp = b_base.add(idx) as *const i8;
            _mm_prefetch::<_MM_HINT_T0>(bp);
        }
    }
}

#[inline(always)]
fn lt_u256(a: [u64; 4], b: [u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

/// 16-way (`2 x 8` interleaved `zmm`) AVX-512 IFMA batched Ethereum `ecrecover` -> 16 addresses.
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
pub unsafe fn ecrecover_address_batch16(
    msgs: &[[u8; 32]; 16],
    sigs: &[[u8; 64]; 16],
    recids: &[u8; 16],
) -> [Option<[u8; 20]>; 16] {
    ecrecover_address_batch16_wg::<12, 11>(msgs, sigs, recids)
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512ifma,avx512vl,avx512bw,avx512dq")]
pub unsafe fn ecrecover_address_batch16_wg<const WG: usize, const NGW: usize>(
    msgs: &[[u8; 32]; 16],
    sigs: &[[u8; 64]; 16],
    recids: &[u8; 16],
) -> [Option<[u8; 20]>; 16] {
    let mut valid_mask = 0xFFFFu16;
    let mut r_arr = [Scalar::ONE; 16];
    let mut s_arr = [Scalar::ONE; 16];
    let mut z_arr = [Scalar::ZERO; 16];
    let mut x_arr = [Fe::ONE; 16];
    let mut y_odd_mask = 0u16;

    for i in 0..16 {
        if recids[i] > 3 {
            valid_mask &= !(1u16 << i);
            continue;
        }
        let Some(r) = Scalar::from_be_bytes_canonical(sigs[i][0..32].try_into().unwrap()) else {
            valid_mask &= !(1u16 << i);
            continue;
        };
        let Some(s) = Scalar::from_be_bytes_canonical(sigs[i][32..64].try_into().unwrap()) else {
            valid_mask &= !(1u16 << i);
            continue;
        };
        if r.is_zero() || s.is_zero() {
            valid_mask &= !(1u16 << i);
            continue;
        }
        let x_fe = if (recids[i] & 2) == 0 {
            Fe(r.0)
        } else {
            if !lt_u256(r.0, P_MINUS_N) {
                valid_mask &= !(1u16 << i);
                continue;
            }
            let mut xw = [0u64; 4];
            let mut c = 0u128;
            for k in 0..4 {
                let sum = r.0[k] as u128 + N[k] as u128 + c;
                xw[k] = sum as u64;
                c = sum >> 64;
            }
            debug_assert!(lt_u256(xw, P));
            Fe(xw)
        };
        r_arr[i] = r;
        s_arr[i] = s;
        z_arr[i] = Scalar::from_be_bytes_reduce(&msgs[i]);
        x_arr[i] = x_fe;
        if (recids[i] & 1) != 0 {
            y_odd_mask |= 1u16 << i;
        }
    }

    // 1. 16-way interleaved AVX-512 IFMA decompress: y = sqrt(x^3 + 7)
    let rx = Fe16::from_fes(&x_arr);
    let seven = Fe16::splat([7, 0, 0, 0, 0]);
    let rhs = rx.sqr().mul(rx).add(seven);
    let y_cand = rhs.sqrt_x16();
    let diff = y_cand.sqr().sub(rhs);
    let y_fes = y_cand.to_fes();
    let diff_fes = diff.to_fes();
    let mut y_canon = [Fe::ONE; 16];
    for i in 0..16 {
        if ((valid_mask >> i) & 1) == 0 {
            continue;
        }
        if !diff_fes[i].is_zero_weak() {
            valid_mask &= !(1u16 << i);
            continue;
        }
        let mut yn = y_fes[i].normalize();
        if ((yn.0[0] & 1) != 0) != (((y_odd_mask >> i) & 1) != 0) {
            yn = yn.neg();
        }
        y_canon[i] = yn;
    }
    let ry = Fe16::from_fes(&y_canon);

    // 2. 16-way Montgomery batch inversion of r_arr mod n (1 SafeGCD for all 16 sigs!)
    let mut pref_n = [Scalar::ONE; 16];
    pref_n[0] = r_arr[0];
    for i in 1..16 {
        pref_n[i] = pref_n[i - 1].mul(r_arr[i]);
    }
    let mut inv_all_n = Scalar(invert_mod_n(pref_n[15].0));
    let mut r_inv = [Scalar::ONE; 16];
    for i in (0..16).rev() {
        r_inv[i] = if i == 0 {
            inv_all_n
        } else {
            inv_all_n.mul(pref_n[i - 1])
        };
        inv_all_n = inv_all_n.mul(r_arr[i]);
    }

    // 3. GLV split + Booth recoding: w_R = 5 (26 windows) + w_G = 12 (11 windows)!
    let mut r1_w = [[0i16; 26]; 16];
    let mut r2_w = [[0i16; 26]; 16];
    let mut g1_w = [[0i16; NGW]; 16];
    let mut g2_w = [[0i16; NGW]; 16];
    for i in 0..16 {
        let u1 = z_arr[i].mul(r_inv[i]).neg();
        let u2 = s_arr[i].mul(r_inv[i]);
        let (g1_h, g2_h) = u1.split_lambda();
        let (r1_h, r2_h) = u2.split_lambda();
        r1_w[i] = booth_recode::<5, 26>(r1_h);
        r2_w[i] = booth_recode::<5, 26>(r2_h);
        g1_w[i] = booth_recode::<WG, NGW>(g1_h);
        g2_w[i] = booth_recode::<WG, NGW>(g2_h);
    }

    let (r_tx, r_tx_lam, r_ty, global_z) = build_r_table_x16(rx, ry);
    let gz2 = global_z.sqr();
    let gz3 = gz2.mul(global_z);

    let top_g = NGW - 1;
    prefetch_g12_window_gen(&g1_w, &g2_w, top_g);

    let mut acc = Jac16::identity();
    let mut fallback_mask = 0u16;
    let mut cur_bit = 125u32.max((top_g * WG) as u32);
    let mut r_win: isize = 25;
    let mut g_win: isize = top_g as isize;

    while r_win >= 0 || g_win >= 0 {
        let next_r = if r_win >= 0 { (r_win as u32) * 5 } else { 0 };
        let next_g = if g_win >= 0 { (g_win as u32) * (WG as u32) } else { 0 };
        let target = if r_win < 0 {
            next_g
        } else if g_win < 0 {
            next_r
        } else {
            next_r.max(next_g)
        };
        if cur_bit > target {
            acc.dbl_n(cur_bit - target);
            cur_bit = target;
        }
        if r_win >= 0 && next_r == target {
            let w = r_win as usize;
            let d_r1: [i16; 16] = core::array::from_fn(|l| r1_w[l][w]);
            let (bx, by, m) = select_r16_x16(&r_tx, &r_ty, &d_r1);
            fallback_mask |= acc.add_affine_masked(&bx, &by, m);

            let d_r2: [i16; 16] = core::array::from_fn(|l| r2_w[l][w]);
            let (bx, by, m) = select_r16_x16(&r_tx_lam, &r_ty, &d_r2);
            fallback_mask |= acc.add_affine_masked(&bx, &by, m);
            r_win -= 1;
        }
        if g_win >= 0 && next_g == target {
            let w = g_win as usize;
            let d_g1: [i16; 16] = core::array::from_fn(|l| g1_w[l][w]);
            let (bx, by, m) = gather_g12_x16(&d_g1, false);
            fallback_mask |= acc.add_affine_global_z_masked(&bx, &by, &global_z, &gz2, &gz3, m);

            let d_g2: [i16; 16] = core::array::from_fn(|l| g2_w[l][w]);
            let (bx, by, m) = gather_g12_x16(&d_g2, true);
            fallback_mask |= acc.add_affine_global_z_masked(&bx, &by, &global_z, &gz2, &gz3, m);
            g_win -= 1;
            if g_win >= 0 {
                prefetch_g12_window_gen(&g1_w, &g2_w, g_win as usize);
            }
        }
    }

    // 5. 16-way Montgomery batch inversion of Z_final mod p (1 SafeGCD for all 16 sigs!)
    let z_final = acc.z.mul(global_z);
    let z_fes = z_final.to_fes();
    let mut z_safe = [Fe::ONE; 16];
    for i in 0..16 {
        let zn = z_fes[i].normalize();
        if ((acc.inf_mask >> i) & 1) != 0 || zn == Fe::ZERO {
            valid_mask &= !(1u16 << i);
        } else {
            z_safe[i] = zn;
        }
    }

    let mut pref_p = [Fe::ONE; 16];
    pref_p[0] = z_safe[0];
    for i in 1..16 {
        pref_p[i] = pref_p[i - 1].mul(z_safe[i]);
    }
    let mut inv_all_p = Fe(invert_mod_p(pref_p[15].normalize().0));
    let mut z_inv = [Fe::ONE; 16];
    for i in (0..16).rev() {
        z_inv[i] = if i == 0 {
            inv_all_p
        } else {
            inv_all_p.mul(pref_p[i - 1])
        };
        inv_all_p = inv_all_p.mul(z_safe[i]);
    }

    let z_inv16 = Fe16::from_fes(&z_inv);
    let z_inv2 = z_inv16.sqr();
    let z_inv3 = z_inv2.mul(z_inv16);
    let qx = acc.x.mul(z_inv2).to_fes();
    let qy = acc.y.mul(z_inv3).to_fes();

    // 6. 2 x 8-way AVX-512 Keccak-256 directly to 16 Ethereum addresses!
    let mut pk0 = [[0u8; 64]; 8];
    let mut pk1 = [[0u8; 64]; 8];
    for i in 0..8 {
        qx[i].write_be_bytes((&mut pk0[i][0..32]).try_into().unwrap());
        qy[i].write_be_bytes((&mut pk0[i][32..64]).try_into().unwrap());
        qx[i + 8].write_be_bytes((&mut pk1[i][0..32]).try_into().unwrap());
        qy[i + 8].write_be_bytes((&mut pk1[i][32..64]).try_into().unwrap());
    }
    let a0 = keccak256_64_x8_addresses(&pk0);
    let a1 = keccak256_64_x8_addresses(&pk1);

    let mut out = [None; 16];
    for i in 0..16 {
        if ((fallback_mask >> i) & 1) != 0 {
            out[i] = ecrecover_address(&msgs[i], &sigs[i], recids[i]);
        } else if ((valid_mask >> i) & 1) != 0 {
            out[i] = Some(if i < 8 { a0[i] } else { a1[i - 8] });
        }
    }
    out
}

