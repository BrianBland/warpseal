//! Generates precomputed odd multiples of secp256k1 generator G:
//! `G_ODD[i] = (2*i + 1) * G` for `i in 0..(1 << (WINDOW_G - 2))`
//! using exact big-integer arithmetic and Montgomery batch inversion.

use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

const WINDOW_G: usize = 15;
const TABLE_SIZE: usize = 1 << (WINDOW_G - 2); // 8,192 points = 512 KiB

// p = 2^256 - 0x1000003D1
const P: [u64; 4] = [
    0xFFFFFFFE_FFFFFC2F,
    0xFFFFFFFF_FFFFFFFF,
    0xFFFFFFFF_FFFFFFFF,
    0xFFFFFFFF_FFFFFFFF,
];
const K: u64 = 0x1000003D1;

const GX: [u64; 4] = [
    0x59F2815B16F81798,
    0x029BFCDB2DCE28D9,
    0x55A06295CE870B07,
    0x79BE667EF9DCBBAC,
];
const GY: [u64; 4] = [
    0x9C47D08FFB10D4B8,
    0xFD17B448A6855419,
    0x5DA4FBFC0E1108A8,
    0x483ADA7726A3C465,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fe([u64; 4]);

impl Fe {
    const ZERO: Self = Self([0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0]);

    fn cmp(a: [u64; 4], b: [u64; 4]) -> std::cmp::Ordering {
        for i in (0..4).rev() {
            if a[i] != b[i] {
                return a[i].cmp(&b[i]);
            }
        }
        std::cmp::Ordering::Equal
    }

    fn normalize(self) -> Self {
        if Self::cmp(self.0, P) != std::cmp::Ordering::Less {
            let mut r = [0u64; 4];
            let mut borrow = 0u128;
            for i in 0..4 {
                let d = (self.0[i] as u128).wrapping_sub(P[i] as u128).wrapping_sub(borrow);
                r[i] = d as u64;
                borrow = (d >> 127) & 1;
            }
            Self(r)
        } else {
            self
        }
    }

    fn add(self, rhs: Self) -> Self {
        let mut r = [0u64; 4];
        let mut c = 0u128;
        for i in 0..4 {
            let s = self.0[i] as u128 + rhs.0[i] as u128 + c;
            r[i] = s as u64;
            c = s >> 64;
        }
        if c != 0 {
            let mut c2 = K as u128;
            for i in 0..4 {
                let s = r[i] as u128 + c2;
                r[i] = s as u64;
                c2 = s >> 64;
            }
        }
        Self(r).normalize()
    }

    fn sub(self, rhs: Self) -> Self {
        let mut r = [0u64; 4];
        let mut b = 0u128;
        for i in 0..4 {
            let d = (self.0[i] as u128).wrapping_sub(rhs.0[i] as u128).wrapping_sub(b);
            r[i] = d as u64;
            b = (d >> 127) & 1;
        }
        if b != 0 {
            let mut c = 0u128;
            for i in 0..4 {
                let s = r[i] as u128 + P[i] as u128 + c;
                r[i] = s as u64;
                c = s >> 64;
            }
        }
        Self(r).normalize()
    }

    fn dbl(self) -> Self {
        self.add(self)
    }

    fn mul(self, rhs: Self) -> Self {
        let mut prod = [0u64; 8];
        for i in 0..4 {
            let mut c = 0u128;
            for j in 0..4 {
                let v = prod[i + j] as u128 + (self.0[i] as u128) * (rhs.0[j] as u128) + c;
                prod[i + j] = v as u64;
                c = v >> 64;
            }
            prod[i + 4] = c as u64;
        }
        // Reduce: low + high * K
        let mut r = [0u64; 4];
        let mut c = 0u128;
        for i in 0..4 {
            let v = prod[i] as u128 + (prod[i + 4] as u128) * (K as u128) + c;
            r[i] = v as u64;
            c = v >> 64;
        }
        // Fold top carry c * K
        let mut c2 = c * (K as u128);
        for i in 0..4 {
            let v = r[i] as u128 + (c2 & 0xFFFF_FFFF_FFFF_FFFF);
            r[i] = v as u64;
            c2 = (c2 >> 64) + (v >> 64);
        }
        if c2 != 0 {
            let mut c3 = c2 * (K as u128);
            for i in 0..4 {
                let v = r[i] as u128 + c3;
                r[i] = v as u64;
                c3 = v >> 64;
            }
        }
        Self(r).normalize()
    }

    fn sqr(self) -> Self {
        self.mul(self)
    }

    fn pow_p_minus_2(self) -> Self {
        // Fermat inversion for build-time table generation (only called ONCE!)
        let exp: [u64; 4] = [
            0xFFFFFFFE_FFFFFC2D,
            0xFFFFFFFF_FFFFFFFF,
            0xFFFFFFFF_FFFFFFFF,
            0xFFFFFFFF_FFFFFFFF,
        ];
        let mut acc = Self::ONE;
        let mut base = self;
        for limb in exp {
            for bit in 0..64 {
                if (limb >> bit) & 1 != 0 {
                    acc = acc.mul(base);
                }
                base = base.sqr();
            }
        }
        acc
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let gx = Fe(GX);
    let gy = Fe(GY);

    // Co-Z Jacobian stepping (identical to needlefish / libsecp256k1):
    // In Z = gy frame: G = (gx*gy^2, gy^4), 2G = (step_x, step_y).
    let xx = gx.sqr();
    let yy = gy.sqr();
    let inv2 = Fe([
        0xFFFFFFFF_7FFFFE18,
        0xFFFFFFFF_FFFFFFFF,
        0xFFFFFFFF_FFFFFFFF,
        0x7FFFFFFF_FFFFFFFF,
    ]); // (p + 1) / 2
    assert_eq!(inv2.dbl(), Fe::ONE);
    let l = xx.add(xx.mul(inv2));
    let t = gx.mul(yy);
    let yyyy = yy.sqr();
    let mut step_x = l.sqr().sub(t.dbl());
    let mut step_y = l.mul(t.sub(step_x)).sub(yyyy);

    let mut xs = vec![Fe::ZERO; TABLE_SIZE];
    let mut ys = vec![Fe::ZERO; TABLE_SIZE];
    let mut zr = vec![Fe::ONE; TABLE_SIZE];
    xs[0] = t;
    ys[0] = yyyy;
    let mut cur_x = t;
    let mut cur_y = yyyy;
    let mut z_prod = gy;

    for idx in 1..TABLE_SIZE {
        let h = step_x.sub(cur_x);
        let r = step_y.sub(cur_y);
        let hh = h.sqr();
        let hhh = h.mul(hh);
        let v = cur_x.mul(hh);
        let nx = r.sqr().sub(hhh).sub(v.dbl());
        let ny = r.mul(v.sub(nx)).sub(cur_y.mul(hhh));
        if idx + 1 < TABLE_SIZE {
            step_x = v.add(hhh);
            step_y = step_y.mul(hhh);
        }
        cur_x = nx;
        cur_y = ny;
        xs[idx] = nx;
        ys[idx] = ny;
        zr[idx] = h;
        z_prod = z_prod.mul(h);
    }

    let mut table = vec![([0u64; 4], [0u64; 4]); TABLE_SIZE];
    let mut inv_z = z_prod.pow_p_minus_2();
    assert_eq!(inv_z.mul(z_prod), Fe::ONE);

    for idx in (0..TABLE_SIZE).rev() {
        let inv_z2 = inv_z.sqr();
        let inv_z3 = inv_z2.mul(inv_z);
        let ax = xs[idx].mul(inv_z2);
        let ay = ys[idx].mul(inv_z3);
        table[idx] = (ax.0, ay.0);
        if idx > 0 {
            inv_z = inv_z.mul(zr[idx]);
        }
    }
    assert_eq!(table[0].0, GX);
    assert_eq!(table[0].1, GY);
    // Spot-check curve equation y^2 = x^3 + 7 on last entry
    let last_x = Fe(table[TABLE_SIZE - 1].0);
    let last_y = Fe(table[TABLE_SIZE - 1].1);
    assert_eq!(last_y.sqr(), last_x.sqr().mul(last_x).add(Fe([7, 0, 0, 0])));

    let out_dir = env::var("OUT_DIR").unwrap();
    let out_path = Path::new(&out_dir).join("g_odd_table.rs");
    let mut f = BufWriter::new(File::create(out_path).unwrap());

    writeln!(f, "pub const WINDOW_G: usize = {WINDOW_G};").unwrap();
    writeln!(f, "pub const G_TABLE_SIZE: usize = {TABLE_SIZE};").unwrap();
    writeln!(f, "#[repr(C, align(64))]").unwrap();
    writeln!(f, "pub struct AlignedGTable(pub [[u64; 8]; G_TABLE_SIZE]);").unwrap();
    writeln!(f, "pub static G_ODD: AlignedGTable = AlignedGTable([").unwrap();
    for (x, y) in &table {
        writeln!(
            f,
            "    [{:#018x}, {:#018x}, {:#018x}, {:#018x}, {:#018x}, {:#018x}, {:#018x}, {:#018x}],",
            x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]
        )
        .unwrap();
    }
    writeln!(f, "]);").unwrap();

    let mask52 = (1u64 << 52) - 1;
    let to52 = |w: [u64; 4]| -> [u64; 5] {
        [
            w[0] & mask52,
            ((w[0] >> 52) | (w[1] << 12)) & mask52,
            ((w[1] >> 40) | (w[2] << 24)) & mask52,
            ((w[2] >> 28) | (w[3] << 36)) & mask52,
            w[3] >> 16,
        ]
    };

    // Generate [1G, 2G, 3G, ..., 2048G] in 5x52 limbs (160 KiB) for divergence-free 8-way w=12 batch ecmul.
    const G_BATCH_SIZE: usize = 2048;
    let mut bx = vec![Fe::ZERO; G_BATCH_SIZE];
    let mut by = vec![Fe::ZERO; G_BATCH_SIZE];
    let mut bz = vec![Fe::ONE; G_BATCH_SIZE];
    bx[0] = gx;
    by[0] = gy;
    bz[0] = Fe::ONE;
    // 2G = dbl(G)
    {
        let x2 = l.sqr().sub(t.dbl());
        let y2 = l.mul(t.sub(x2)).sub(yyyy);
        bx[1] = x2;
        by[1] = y2;
        bz[1] = gy;
    }
    for i in 2..G_BATCH_SIZE {
        let z1 = bz[i - 1];
        let z1z1 = z1.sqr();
        let u2 = gx.mul(z1z1);
        let s2 = gy.mul(z1).mul(z1z1);
        let h = u2.sub(bx[i - 1]);
        let r = s2.sub(by[i - 1]);
        let hh = h.sqr();
        let hhh = h.mul(hh);
        let v = bx[i - 1].mul(hh);
        let x3 = r.sqr().sub(hhh).sub(v.dbl());
        let y3 = r.mul(v.sub(x3)).sub(by[i - 1].mul(hhh));
        let z3 = z1.mul(h);
        bx[i] = x3;
        by[i] = y3;
        bz[i] = z3;
    }
    let mut pref = vec![Fe::ONE; G_BATCH_SIZE];
    pref[0] = bz[0];
    for i in 1..G_BATCH_SIZE {
        pref[i] = pref[i - 1].mul(bz[i]);
    }
    let mut inv_all = pref[G_BATCH_SIZE - 1].pow_p_minus_2();
    for i in (0..G_BATCH_SIZE).rev() {
        let zi = if i == 0 {
            inv_all
        } else {
            inv_all.mul(pref[i - 1])
        };
        inv_all = inv_all.mul(bz[i]);
        let zi2 = zi.sqr();
        let zi3 = zi2.mul(zi);
        bx[i] = bx[i].mul(zi2);
        by[i] = by[i].mul(zi3);
    }
    assert_eq!(bx[0].0, GX);
    assert_eq!(by[0].0, GY);
    assert_eq!(bx[2].0, table[1].0, "3G.x mismatch");
    assert_eq!(by[2].0, table[1].1, "3G.y mismatch");
    assert_eq!(
        by[G_BATCH_SIZE - 1].sqr(),
        bx[G_BATCH_SIZE - 1]
            .sqr()
            .mul(bx[G_BATCH_SIZE - 1])
            .add(Fe([7, 0, 0, 0]))
    );

    writeln!(f, "#[cfg(target_arch = \"x86_64\")]").unwrap();
    writeln!(f, "pub const G_BATCH_SIZE: usize = {G_BATCH_SIZE};").unwrap();
    writeln!(f, "#[cfg(target_arch = \"x86_64\")]").unwrap();
    writeln!(f, "#[repr(C, align(64))]").unwrap();
    writeln!(f, "pub struct G12BitTable52(pub [[u64; 10]; G_BATCH_SIZE]);").unwrap();
    writeln!(f, "#[cfg(target_arch = \"x86_64\")]").unwrap();
    writeln!(f, "pub static G_12BIT_52: G12BitTable52 = G12BitTable52([").unwrap();
    for i in 0..G_BATCH_SIZE {
        let x52 = to52(bx[i].0);
        let y52 = to52(by[i].0);
        writeln!(
            f,
            "    [{:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}],",
            x52[0], x52[1], x52[2], x52[3], x52[4], y52[0], y52[1], y52[2], y52[3], y52[4]
        )
        .unwrap();
    }
    writeln!(f, "]);").unwrap();

    // Pre-multiplied beta * G_12BIT_52.x (80 KiB) so batch G2 stream needs ZERO runtime BETA multiplies!
    let beta = Fe([
        0xC1396C28719501EE,
        0x9CF0497512F58995,
        0x6E64479EAC3434E9,
        0x7AE96A2B657C0710,
    ]);
    writeln!(f, "#[cfg(target_arch = \"x86_64\")]").unwrap();
    writeln!(f, "#[repr(C, align(64))]").unwrap();
    writeln!(f, "pub struct G12BitBetaX52(pub [[u64; 5]; G_BATCH_SIZE]);").unwrap();
    writeln!(f, "#[cfg(target_arch = \"x86_64\")]").unwrap();
    writeln!(f, "pub static G_12BIT_BETA_X52: G12BitBetaX52 = G12BitBetaX52([").unwrap();
    for i in 0..G_BATCH_SIZE {
        let bx52 = to52(bx[i].mul(beta).0);
        writeln!(
            f,
            "    [{:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}],",
            bx52[0], bx52[1], bx52[2], bx52[3], bx52[4]
        )
        .unwrap();
    }
    writeln!(f, "]);").unwrap();
}
