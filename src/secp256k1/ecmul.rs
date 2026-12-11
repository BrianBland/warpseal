//! Variable-time single-call secp256k1 `ecrecover`:
//! GLV 4-stream wNAF Strauss-Shamir with `global_z` co-Z `R` table (`r_window = 5`),
//! precomputed `G_ODD` (`WINDOW_G = 15`, 512 KiB), software L2 prefetching, and SafeGCD.

use crate::keccak::keccak256_64_address;
use super::{
    field::{BETA, Fe, P},
    
    safegcd::{invert_mod_n, invert_mod_p},
    scalar::{P_MINUS_N, Scalar, WnafStream, wnaf_recode},
    table::{G_ODD, WINDOW_G},
};

const R_WINDOW: u32 = 5;
const R_TABLE_SIZE: usize = 1 << (R_WINDOW - 2); // 8 odd multiples: R, 3R, ..., 15R

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Affine {
    pub x: Fe,
    pub y: Fe,
}

#[derive(Clone, Copy, Debug)]
pub struct Jacobian {
    pub x: Fe,
    pub y: Fe,
    pub z: Fe,
    pub infinity: bool,
}

impl Jacobian {
    pub const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ZERO,
        infinity: true,
    };

    /// `count` consecutive doublings using libsecp256k1's 3M + 4S formula:
    /// `L = 3/2 X^2`, `S = Y^2`, `X3 = L^2 - 2 X S`, `Y3 = L(X S - X3) - S^2`, `Z3 = Y Z`.
    #[inline(always)]
    pub fn dbl_n(&mut self, count: u32) {
        if self.infinity {
            return;
        }
        let mut x = self.x;
        let mut y = self.y;
        let mut z = self.z;
        for _ in 0..count {
            let z3 = y.mul(z);
            let s = y.sqr();
            let xx = x.sqr();
            let l = xx.add(xx.half());
            let xs = x.mul(s);
            let x3 = l.sqr().sub(xs.dbl());
            let y3 = l.mul(xs.sub(x3)).sub(s.sqr());
            x = x3;
            y = y3;
            z = z3;
        }
        self.x = x;
        self.y = y;
        self.z = z;
    }

    /// Mixed addition of an affine point `b` in the current `global_z` frame (8M + 3S).
    #[inline(always)]
    pub fn add_affine(&mut self, b: Affine) {
        if self.infinity {
            self.x = b.x;
            self.y = b.y;
            self.z = Fe::ONE;
            self.infinity = false;
            return;
        }
        let z1z1 = self.z.sqr();
        let u2 = b.x.mul(z1z1);
        let s2 = b.y.mul(self.z).mul(z1z1);
        let h = u2.sub(self.x);
        let r = s2.sub(self.y);
        if h.is_zero_weak() {
            if r.is_zero_weak() {
                self.dbl_n(1);
            } else {
                *self = Self::IDENTITY;
            }
            return;
        }
        let hh = h.sqr();
        let hhh = h.mul(hh);
        let v = self.x.mul(hh);
        let x3 = r.sqr().sub(hhh).sub(v.dbl());
        let y3 = r.mul(v.sub(x3)).sub(self.y.mul(hhh));
        let z3 = self.z.mul(h);
        self.x = x3;
        self.y = y3;
        self.z = z3;
    }

    /// Mixed addition of a real affine G multiple into an accumulator in `global_z` frame (8M + 4S).
    #[inline(always)]
    pub fn add_affine_global_z(&mut self, b: Affine, global_z: Fe) {
        if self.infinity {
            let gz2 = global_z.sqr();
            self.x = b.x.mul(gz2);
            self.y = b.y.mul(gz2.mul(global_z));
            self.z = Fe::ONE;
            self.infinity = false;
            return;
        }
        let az = self.z.mul(global_z);
        let z1z1 = az.sqr();
        let u2 = b.x.mul(z1z1);
        let s2 = b.y.mul(az).mul(z1z1);
        let h = u2.sub(self.x);
        let r = s2.sub(self.y);
        if h.is_zero_weak() {
            if r.is_zero_weak() {
                self.dbl_n(1);
            } else {
                *self = Self::IDENTITY;
            }
            return;
        }
        let hh = h.sqr();
        let hhh = h.mul(hh);
        let v = self.x.mul(hh);
        let x3 = r.sqr().sub(hhh).sub(v.dbl());
        let y3 = r.mul(v.sub(x3)).sub(self.y.mul(hhh));
        let z3 = self.z.mul(h);
        self.x = x3;
        self.y = y3;
        self.z = z3;
    }

    #[inline]
    pub fn to_affine(self) -> Option<Affine> {
        if self.infinity {
            return None;
        }
        let z_norm = self.z.normalize();
        if z_norm == Fe::ZERO {
            return None;
        }
        let z_inv = Fe(invert_mod_p(z_norm.0));
        let z_inv2 = z_inv.sqr();
        let x = self.x.mul(z_inv2).normalize();
        let y = self.y.mul(z_inv2.mul(z_inv)).normalize();
        Some(Affine { x, y })
    }
}

struct RTable {
    entries: [Affine; R_TABLE_SIZE],
    entries_lambda: [Affine; R_TABLE_SIZE],
    global_z: Fe,
}

/// Builds odd multiples `[R, 3R, ..., 15R]` and their `lambda`-images in a shared `global_z`
/// isomorphic frame with zero modular inversions (co-Z Jacobian stepping).
#[inline]
fn build_r_table(r: Affine) -> RTable {
    let px = r.x;
    let py = r.y;
    let xx = px.sqr();
    let yy = py.sqr();
    let l = xx.add(xx.half());
    let t = px.mul(yy);
    let yyyy = yy.sqr();
    let mut step_x = l.sqr().sub(t.dbl());
    let mut step_y = l.mul(t.sub(step_x)).sub(yyyy);

    let mut entries = [Affine {
        x: Fe::ZERO,
        y: Fe::ZERO,
    }; R_TABLE_SIZE];
    let mut ratios = [Fe::ONE; R_TABLE_SIZE];
    entries[0] = Affine { x: t, y: yyyy };
    let mut cur_x = t;
    let mut cur_y = yyyy;

    for idx in 1..R_TABLE_SIZE {
        let h = step_x.sub(cur_x);
        let rv = step_y.sub(cur_y);
        let hh = h.sqr();
        let hhh = h.mul(hh);
        let v = cur_x.mul(hh);
        let nx = rv.sqr().sub(hhh).sub(v.dbl());
        let ny = rv.mul(v.sub(nx)).sub(cur_y.mul(hhh));
        if idx + 1 < R_TABLE_SIZE {
            step_x = v.add(hhh);
            step_y = step_y.mul(hhh);
        }
        cur_x = nx;
        cur_y = ny;
        entries[idx] = Affine { x: nx, y: ny };
        ratios[idx] = h;
    }

    let mut scale = Fe::ONE;
    for idx in (0..R_TABLE_SIZE - 1).rev() {
        scale = scale.mul(ratios[idx + 1]);
        let scale_sq = scale.sqr();
        entries[idx].x = entries[idx].x.mul(scale_sq);
        entries[idx].y = entries[idx].y.mul(scale_sq.mul(scale));
    }

    let mut entries_lambda = entries;
    for e in &mut entries_lambda {
        e.x = e.x.mul(BETA);
    }

    RTable {
        entries,
        entries_lambda,
        global_z: py.mul(scale),
    }
}

#[derive(Clone, Copy)]
struct Event {
    bit: u8,
    /// kind: 0=r1, 1=r2, 2=g1, 3=g2
    kind: u8,
    neg: bool,
    idx: u16,
}

#[inline(always)]
fn push_stream_events(
    stream: &WnafStream,
    kind: u8,
    events: &mut [Event; 96],
    len: &mut usize,
) {
    let n = stream.count as usize;
    for i in 0..n {
        let d = stream.digits[i];
        let neg = d < 0;
        let abs_d = d.unsigned_abs();
        events[*len] = Event {
            bit: stream.positions[i],
            kind,
            neg,
            idx: (abs_d - 1) >> 1,
        };
        *len += 1;
    }
}

/// Decompress `x` with requested `y_odd` parity (`y^2 = x^3 + 7`).
#[inline]
pub fn decompress(x: Fe, y_odd: bool) -> Option<Affine> {
    let rhs = x.sqr().mul(x).add(Fe::SEVEN);
    let mut y = rhs.sqrt()?.normalize();
    if ((y.0[0] & 1) != 0) != y_odd {
        y = y.neg();
    }
    Some(Affine { x, y })
}

#[inline(always)]
fn prefetch_g(idx: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
            G_ODD.0.as_ptr().add(idx) as *const i8,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = idx;
}

/// Computes `g_factor * G + r_factor * r_point` in variable time using GLV + event-driven wNAF.
#[inline]
pub fn mul_double_var(g_factor: Scalar, r_factor: Scalar, r_point: Affine) -> Jacobian {
    let (g1_h, g2_h) = g_factor.split_lambda();
    let (r1_h, r2_h) = r_factor.split_lambda();

    let g1 = wnaf_recode::<{ WINDOW_G as u32 }>(g1_h);
    let g2 = wnaf_recode::<{ WINDOW_G as u32 }>(g2_h);
    let r1 = wnaf_recode::<R_WINDOW>(r1_h);
    let r2 = wnaf_recode::<R_WINDOW>(r2_h);

    // Prefetch the highest G entries early while we build the R table!
    if g1.count > 0 {
        let d = g1.digits[(g1.count - 1) as usize].unsigned_abs();
        prefetch_g(((d - 1) >> 1) as usize);
    }
    if g2.count > 0 {
        let d = g2.digits[(g2.count - 1) as usize].unsigned_abs();
        prefetch_g(((d - 1) >> 1) as usize);
    }

    let r_table = build_r_table(r_point);

    // Merge the 4 strictly-increasing streams from MSB to LSB via a tiny 4-way merge
    // (zero sorting overhead — each stream is already sorted by `positions[0..count]`).
    let mut i_r1 = r1.count as isize - 1;
    let mut i_r2 = r2.count as isize - 1;
    let mut i_g1 = g1.count as isize - 1;
    let mut i_g2 = g2.count as isize - 1;

    let mut events = [Event {
        bit: 0,
        kind: 0,
        neg: false,
        idx: 0,
    }; 96];
    let mut ev_len = 0usize;
    let _ = push_stream_events;

    loop {
        let b_r1: i16 = if i_r1 >= 0 {
            r1.positions[i_r1 as usize] as i16
        } else {
            -1
        };
        let b_r2: i16 = if i_r2 >= 0 {
            r2.positions[i_r2 as usize] as i16
        } else {
            -1
        };
        let b_g1: i16 = if i_g1 >= 0 {
            g1.positions[i_g1 as usize] as i16
        } else {
            -1
        };
        let b_g2: i16 = if i_g2 >= 0 {
            g2.positions[i_g2 as usize] as i16
        } else {
            -1
        };
        let max_b = b_r1.max(b_r2).max(b_g1).max(b_g2);
        if max_b < 0 {
            break;
        }
        if b_r1 == max_b {
            let d = r1.digits[i_r1 as usize];
            events[ev_len] = Event {
                bit: max_b as u8,
                kind: 0,
                neg: d < 0,
                idx: (d.unsigned_abs() - 1) >> 1,
            };
            ev_len += 1;
            i_r1 -= 1;
        }
        if b_r2 == max_b {
            let d = r2.digits[i_r2 as usize];
            events[ev_len] = Event {
                bit: max_b as u8,
                kind: 1,
                neg: d < 0,
                idx: (d.unsigned_abs() - 1) >> 1,
            };
            ev_len += 1;
            i_r2 -= 1;
        }
        if b_g1 == max_b {
            let d = g1.digits[i_g1 as usize];
            events[ev_len] = Event {
                bit: max_b as u8,
                kind: 2,
                neg: d < 0,
                idx: (d.unsigned_abs() - 1) >> 1,
            };
            ev_len += 1;
            i_g1 -= 1;
        }
        if b_g2 == max_b {
            let d = g2.digits[i_g2 as usize];
            events[ev_len] = Event {
                bit: max_b as u8,
                kind: 3,
                neg: d < 0,
                idx: (d.unsigned_abs() - 1) >> 1,
            };
            ev_len += 1;
            i_g2 -= 1;
        }
    }

    if ev_len == 0 {
        return Jacobian::IDENTITY;
    }

    // Precompute next G event index for prefetching.
    let mut acc = Jacobian::IDENTITY;
    let mut cur_bit = events[0].bit;

    for pos in 0..ev_len {
        let ev = events[pos];
        let dbls = (cur_bit - ev.bit) as u32;
        if dbls > 0 {
            // Prefetch next G entry before doubling so L2 miss hides behind 3M+4S doublings.
            if ev.kind >= 2 {
                prefetch_g(ev.idx as usize);
            } else if pos + 1 < ev_len && events[pos + 1].kind >= 2 {
                prefetch_g(events[pos + 1].idx as usize);
            }
            acc.dbl_n(dbls);
            cur_bit = ev.bit;
        }
        match ev.kind {
            0 => {
                let mut p = r_table.entries[ev.idx as usize];
                if ev.neg {
                    p.y = p.y.neg_weak();
                }
                acc.add_affine(p);
            }
            1 => {
                let mut p = r_table.entries_lambda[ev.idx as usize];
                if ev.neg {
                    p.y = p.y.neg_weak();
                }
                acc.add_affine(p);
            }
            2 => {
                let raw = &G_ODD.0[ev.idx as usize];
                let x = Fe([raw[0], raw[1], raw[2], raw[3]]);
                let mut y = Fe([raw[4], raw[5], raw[6], raw[7]]);
                if ev.neg {
                    y = y.neg_weak();
                }
                acc.add_affine_global_z(Affine { x, y }, r_table.global_z);
            }
            _ => {
                let raw = &G_ODD.0[ev.idx as usize];
                let x = Fe([raw[0], raw[1], raw[2], raw[3]]).mul(BETA);
                let mut y = Fe([raw[4], raw[5], raw[6], raw[7]]);
                if ev.neg {
                    y = y.neg_weak();
                }
                acc.add_affine_global_z(Affine { x, y }, r_table.global_z);
            }
        }
    }

    if cur_bit > 0 {
        acc.dbl_n(cur_bit as u32);
    }
    if !acc.infinity {
        acc.z = acc.z.mul(r_table.global_z);
    }
    acc
}

/// Recover uncompressed secp256k1 public key point `Q = (x, y)` from `(msg, sig[64], recid)`.
/// `recid` must be in `0..=3` (Ethereum precompile 0x01 only passes `0` or `1`).
#[inline]
pub fn recover_point(msg: &[u8; 32], sig: &[u8; 64], recid: u8) -> Option<Affine> {
    if recid > 3 {
        return None;
    }
    let r = Scalar::from_be_bytes_canonical(sig[0..32].try_into().unwrap())?;
    let s = Scalar::from_be_bytes_canonical(sig[32..64].try_into().unwrap())?;
    if r.is_zero() || s.is_zero() {
        return None;
    }
    let x_fe = if (recid & 2) == 0 {
        Fe(r.0)
    } else {
        // x = r + n, valid iff r < p - n
        if !lt_u256(r.0, P_MINUS_N) {
            return None;
        }
        let mut xw = [0u64; 4];
        let mut c = 0u128;
        for i in 0..4 {
            let sum = r.0[i] as u128 + super::scalar::N[i] as u128 + c;
            xw[i] = sum as u64;
            c = sum >> 64;
        }
        debug_assert!(lt_u256(xw, P));
        Fe(xw)
    };
    let r_point = decompress(x_fe, (recid & 1) != 0)?;
    let z = Scalar::from_be_bytes_reduce(msg);
    let r_inv = Scalar(invert_mod_n(r.0));
    let u1 = z.mul(r_inv).neg();
    let u2 = s.mul(r_inv);
    let jac = mul_double_var(u1, u2, r_point);
    jac.to_affine()
}

/// Full Ethereum `ecrecover`: recovers the 20-byte address directly (no intermediate wrapper).
#[inline]
pub fn ecrecover_address(msg: &[u8; 32], sig: &[u8; 64], recid: u8) -> Option<[u8; 20]> {
    let q = recover_point(msg, sig, recid)?;
    let mut pubkey = [0u8; 64];
    q.x.write_be_bytes((&mut pubkey[0..32]).try_into().unwrap());
    q.y.write_be_bytes((&mut pubkey[32..64]).try_into().unwrap());
    Some(keccak256_64_address(&pubkey))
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
