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

    gen_p256_tables(&out_dir);
    gen_ed25519_tables(&out_dir);
}

fn gen_ed25519_tables(out_dir: &str) {
    // Curve25519 prime p = 2^255 - 19 in 5x51-bit limbs
    const M51: u64 = (1u64 << 51) - 1;
    const D51: [u64; 5] = [
        0x34dca135978a3,
        0x1a8283b156ebd,
        0x5e7a26001c029,
        0x739c663a03cbb,
        0x52036cee2b6ff,
    ];
    const D2_51: [u64; 5] = [
        0x69b9426b2f159,
        0x35050762add7a,
        0x3cf44c0038052,
        0x6738cc7407977,
        0x2406d9dc56dff,
    ];
    const BX51: [u64; 5] = [
        0x62d608f25d51a,
        0x412a4b4f6592a,
        0x75b7171a4b31d,
        0x1ff60527118fe,
        0x216936d3cd6e5,
    ];
    const BY51: [u64; 5] = [
        0x6666666666658,
        0x4cccccccccccc,
        0x1999999999999,
        0x3333333333333,
        0x6666666666666,
    ];

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct F25519([u64; 5]);

    impl F25519 {
        const ZERO: Self = Self([0; 5]);
        const ONE: Self = Self([1, 0, 0, 0, 0]);

        fn reduce(mut l: [u64; 5]) -> Self {
            let mut c = 0u64;
            for i in 0..5 {
                let v = l[i] + c;
                l[i] = v & M51;
                c = v >> 51;
            }
            l[0] += c * 19;
            let c0 = l[0] >> 51;
            l[0] &= M51;
            l[1] += c0;
            Self(l)
        }

        fn canonical(self) -> [u64; 5] {
            let mut l = Self::reduce(self.0).0;
            // Subtract p if >= 2^255 - 19
            let mut q = (l[0] + 19) >> 51;
            q = (l[1] + q) >> 51;
            q = (l[2] + q) >> 51;
            q = (l[3] + q) >> 51;
            q = (l[4] + q) >> 51;
            if q != 0 {
                l[0] += 19;
                for i in 0..5 {
                    let c = l[i] >> 51;
                    l[i] &= M51;
                    if i + 1 < 5 {
                        l[i + 1] += c;
                    }
                }
            }
            l
        }

        fn add(self, rhs: Self) -> Self {
            Self::reduce([
                self.0[0] + rhs.0[0],
                self.0[1] + rhs.0[1],
                self.0[2] + rhs.0[2],
                self.0[3] + rhs.0[3],
                self.0[4] + rhs.0[4],
            ])
        }

        fn sub(self, rhs: Self) -> Self {
            // Add 2*P before subtracting
            Self::reduce([
                self.0[0] + ((1u64 << 52) - 38) - rhs.0[0],
                self.0[1] + ((1u64 << 52) - 2) - rhs.0[1],
                self.0[2] + ((1u64 << 52) - 2) - rhs.0[2],
                self.0[3] + ((1u64 << 52) - 2) - rhs.0[3],
                self.0[4] + ((1u64 << 52) - 2) - rhs.0[4],
            ])
        }

        fn mul(self, rhs: Self) -> Self {
            let a = self.0;
            let b = rhs.0;
            let mut t = [0u128; 5];
            for i in 0..5 {
                for j in 0..5 {
                    let prod = (a[i] as u128) * (b[j] as u128);
                    if i + j < 5 {
                        t[i + j] += prod;
                    } else {
                        t[i + j - 5] += prod * 19;
                    }
                }
            }
            let mut l = [0u64; 5];
            let mut c = 0u128;
            for i in 0..5 {
                let v = t[i] + c;
                l[i] = (v as u64) & M51;
                c = v >> 51;
            }
            let v0 = (l[0] as u128) + c * 19;
            l[0] = (v0 as u64) & M51;
            l[1] += (v0 >> 51) as u64;
            Self::reduce(l)
        }

        fn sqr(self) -> Self {
            self.mul(self)
        }

        fn invert(self) -> Self {
            // a^(2^255 - 21)
            let mut acc = Self::ONE;
            let mut base = self;
            // exp = 2^255 - 21: bits 0..255, all 1 except bits 1, 2, 4 (21 = 16+4+1 -> p-2 = 2^255 - 21 = ...11101011)
            for bit in 0..255 {
                let is_one = if bit < 5 {
                    ((0b01011u32 >> bit) & 1) == 1
                } else {
                    true
                };
                if is_one {
                    acc = acc.mul(base);
                }
                base = base.sqr();
            }
            acc
        }
    }

    // Extended Edwards addition (complete for a = -1)
    let d_fe = F25519(D51);
    let d2_fe = F25519(D2_51);
    let bx = F25519(BX51);
    let by = F25519(BY51);
    // Verify B is on curve: -x^2 + y^2 == 1 + d*x^2*y^2
    let bx2 = bx.sqr();
    let by2 = by.sqr();
    assert_eq!(
        by2.sub(bx2).canonical(),
        F25519::ONE.add(d_fe.mul(bx2).mul(by2)).canonical()
    );

    let b_ypx = by.add(bx);
    let b_ymx = by.sub(bx);
    let b_t2d = d2_fe.mul(bx).mul(by);

    let add_b = |x1: F25519, y1: F25519, z1: F25519, t1: F25519| -> (F25519, F25519, F25519, F25519) {
        let a = y1.sub(x1).mul(b_ymx);
        let b = y1.add(x1).mul(b_ypx);
        let c = t1.mul(b_t2d);
        let d = z1.add(z1);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        (e.mul(f), g.mul(h), f.mul(g), e.mul(h))
    };

    const ED_B_SIZE: usize = 1024; // w_B = 11 signed Booth -> [1B..1024B]
    let mut xs = vec![F25519::ZERO; ED_B_SIZE];
    let mut ys = vec![F25519::ONE; ED_B_SIZE];
    let mut zs = vec![F25519::ONE; ED_B_SIZE];
    let mut ts = vec![F25519::ZERO; ED_B_SIZE];
    xs[0] = bx;
    ys[0] = by;
    zs[0] = F25519::ONE;
    ts[0] = bx.mul(by);
    for i in 1..ED_B_SIZE {
        let (x, y, z, t) = add_b(xs[i - 1], ys[i - 1], zs[i - 1], ts[i - 1]);
        xs[i] = x;
        ys[i] = y;
        zs[i] = z;
        ts[i] = t;
    }

    // Batch invert zs[0..ED_B_SIZE]
    let mut pref = vec![F25519::ONE; ED_B_SIZE];
    pref[0] = zs[0];
    for i in 1..ED_B_SIZE {
        pref[i] = pref[i - 1].mul(zs[i]);
    }
    let mut inv_all = pref[ED_B_SIZE - 1].invert();
    let mut ax = vec![F25519::ZERO; ED_B_SIZE];
    let mut ay = vec![F25519::ONE; ED_B_SIZE];
    for i in (0..ED_B_SIZE).rev() {
        let zi = if i == 0 { inv_all } else { inv_all.mul(pref[i - 1]) };
        inv_all = inv_all.mul(zs[i]);
        ax[i] = xs[i].mul(zi);
        ay[i] = ys[i].mul(zi);
    }
    assert_eq!(ax[0].canonical(), BX51);
    assert_eq!(ay[0].canonical(), BY51);
    let lx2 = ax[ED_B_SIZE - 1].sqr();
    let ly2 = ay[ED_B_SIZE - 1].sqr();
    assert_eq!(
        ly2.sub(lx2).canonical(),
        F25519::ONE.add(d_fe.mul(lx2).mul(ly2)).canonical()
    );

    // Emit affine Niels table: each entry is [y+x (5), y-x (5), 2*d*x*y (5)] = 15 u64s (120 bytes)
    let dest = Path::new(out_dir).join("ed25519_table.rs");
    let mut f = BufWriter::new(File::create(dest).unwrap());
    writeln!(f, "pub const ED25519_B_SIZE: usize = {ED_B_SIZE};").unwrap();
    writeln!(f, "#[repr(C, align(64))]").unwrap();
    writeln!(f, "pub struct Ed25519BTable51(pub [[u64; 15]; ED25519_B_SIZE]);").unwrap();
    writeln!(f, "pub static ED25519_B_11BIT_51: Ed25519BTable51 = Ed25519BTable51([").unwrap();
    for i in 0..ED_B_SIZE {
        let ypx = ay[i].add(ax[i]).canonical();
        let ymx = ay[i].sub(ax[i]).canonical();
        let t2d = d2_fe.mul(ax[i]).mul(ay[i]).canonical();
        writeln!(
            f,
            "    [{:#015x},{:#015x},{:#015x},{:#015x},{:#015x},{:#015x},{:#015x},{:#015x},{:#015x},{:#015x},{:#015x},{:#015x},{:#015x},{:#015x},{:#015x}],",
            ypx[0], ypx[1], ypx[2], ypx[3], ypx[4],
            ymx[0], ymx[1], ymx[2], ymx[3], ymx[4],
            t2d[0], t2d[1], t2d[2], t2d[3], t2d[4],
        )
        .unwrap();
    }
    writeln!(f, "]);").unwrap();
}

fn gen_p256_tables(out_dir: &str) {
    // NIST P-256 (secp256r1) prime: p = 2^256 - 2^224 + 2^192 + 2^96 - 1
    const P256: [u64; 4] = [
        0xFFFF_FFFF_FFFF_FFFF,
        0x0000_0000_FFFF_FFFF,
        0x0000_0000_0000_0000,
        0xFFFF_FFFF_0000_0001,
    ];
    // R256 = 2^256 mod p, R256^2 mod p
    const R256: [u64; 4] = [
        0x0000_0000_0000_0001,
        0xFFFF_FFFF_0000_0000,
        0xFFFF_FFFF_FFFF_FFFF,
        0x0000_0000_FFFF_FFFE,
    ];
    const R256_SQ: [u64; 4] = [
        0x0000_0000_0000_0003,
        0xFFFF_FFFB_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFE,
        0x0000_0004_FFFF_FFFD,
    ];
    // R260 = 2^260 mod p (for 5x52 Montgomery)
    const R260: [u64; 4] = [
        0x0000_0000_0000_0010,
        0xFFFF_FFF0_0000_0000,
        0xFFFF_FFFF_FFFF_FFFF,
        0x0000_000F_FFFF_FFEF,
    ];
    const GX: [u64; 4] = [
        0xF4A1_3945_D898_C296,
        0x7703_7D81_2DEB_33A0,
        0xF8BC_E6E5_63A4_40F2,
        0x6B17_D1F2_E12C_4247,
    ];
    const GY: [u64; 4] = [
        0xCBB6_4068_37BF_51F5,
        0x2BCE_3357_6B31_5ECE,
        0x8EE7_EB4A_7C0F_9E16,
        0x4FE3_42E2_FE1A_7F9B,
    ];
    const B_COEFF: [u64; 4] = [
        0x3BCE_3C3E_27D2_604B,
        0x651D_06B0_CC53_B0F6,
        0xB3EB_BD55_7698_86BC,
        0x5AC6_35D8_AA3A_93E7,
    ];

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct PFe([u64; 4]); // 4x64 Montgomery (R = 2^256)

    impl PFe {
        const ZERO: Self = Self([0; 4]);
        const ONE: Self = Self(R256);

        fn sub_p_if_ge(mut a: [u64; 4], carry: bool) -> [u64; 4] {
            let (d0, b0) = a[0].overflowing_sub(P256[0]);
            let (d1, b1a) = a[1].overflowing_sub(P256[1]);
            let (d1, b1b) = d1.overflowing_sub(b0 as u64);
            let b1 = b1a || b1b;
            let (d2, b2a) = a[2].overflowing_sub(P256[2]);
            let (d2, b2b) = d2.overflowing_sub(b1 as u64);
            let b2 = b2a || b2b;
            let (d3, b3a) = a[3].overflowing_sub(P256[3]);
            let (d3, b3b) = d3.overflowing_sub(b2 as u64);
            let b3 = b3a || b3b;
            if carry || !b3 {
                a = [d0, d1, d2, d3];
            }
            a
        }

        fn add(self, rhs: Self) -> Self {
            let (s0, c0) = self.0[0].overflowing_add(rhs.0[0]);
            let (s1, c1a) = self.0[1].overflowing_add(rhs.0[1]);
            let (s1, c1b) = s1.overflowing_add(c0 as u64);
            let c1 = c1a || c1b;
            let (s2, c2a) = self.0[2].overflowing_add(rhs.0[2]);
            let (s2, c2b) = s2.overflowing_add(c1 as u64);
            let c2 = c2a || c2b;
            let (s3, c3a) = self.0[3].overflowing_add(rhs.0[3]);
            let (s3, c3b) = s3.overflowing_add(c2 as u64);
            Self(Self::sub_p_if_ge([s0, s1, s2, s3], c3a || c3b))
        }

        fn sub(self, rhs: Self) -> Self {
            let (d0, b0) = self.0[0].overflowing_sub(rhs.0[0]);
            let (d1, b1a) = self.0[1].overflowing_sub(rhs.0[1]);
            let (d1, b1b) = d1.overflowing_sub(b0 as u64);
            let b1 = b1a || b1b;
            let (d2, b2a) = self.0[2].overflowing_sub(rhs.0[2]);
            let (d2, b2b) = d2.overflowing_sub(b1 as u64);
            let b2 = b2a || b2b;
            let (d3, b3a) = self.0[3].overflowing_sub(rhs.0[3]);
            let (d3, b3b) = d3.overflowing_sub(b2 as u64);
            if b3a || b3b {
                let (s0, c0) = d0.overflowing_add(P256[0]);
                let (s1, c1a) = d1.overflowing_add(P256[1]);
                let (s1, c1b) = s1.overflowing_add(c0 as u64);
                let c1 = c1a || c1b;
                let (s2, c2a) = d2.overflowing_add(P256[2]);
                let (s2, c2b) = s2.overflowing_add(c1 as u64);
                let c2 = c2a || c2b;
                let s3 = d3.wrapping_add(P256[3]).wrapping_add(c2 as u64);
                Self([s0, s1, s2, s3])
            } else {
                Self([d0, d1, d2, d3])
            }
        }

        fn mul(self, rhs: Self) -> Self {
            // 4x64 schoolbook + Montgomery reduction (-p^-1 = 1 mod 2^64)
            let mut t = [0u128; 9];
            for i in 0..4 {
                let ai = self.0[i] as u128;
                let mut c = 0u128;
                for j in 0..4 {
                    let v = t[i + j] + ai * (rhs.0[j] as u128) + c;
                    t[i + j] = v & 0xFFFF_FFFF_FFFF_FFFF;
                    c = v >> 64;
                }
                t[i + 4] += c;
            }
            for i in 0..4 {
                let q = t[i] as u64 as u128;
                let mut c = 0u128;
                for j in 0..4 {
                    let v = t[i + j] + q * (P256[j] as u128) + c;
                    t[i + j] = v & 0xFFFF_FFFF_FFFF_FFFF;
                    c = v >> 64;
                }
                let mut k = i + 4;
                while c > 0 {
                    let v = t[k] + c;
                    t[k] = v & 0xFFFF_FFFF_FFFF_FFFF;
                    c = v >> 64;
                    k += 1;
                }
            }
            let out = [t[4] as u64, t[5] as u64, t[6] as u64, t[7] as u64];
            Self(Self::sub_p_if_ge(out, t[8] != 0))
        }

        fn sqr(self) -> Self {
            self.mul(self)
        }

        fn to_mont(a: [u64; 4]) -> Self {
            Self(a).mul(Self(R256_SQ))
        }

        fn from_mont(self) -> [u64; 4] {
            self.mul(Self([1, 0, 0, 0])).0
        }

        fn pow_p_minus_2(self) -> Self {
            // P - 2
            let exp: [u64; 4] = [
                0xFFFF_FFFF_FFFF_FFFD,
                0x0000_0000_FFFF_FFFF,
                0x0000_0000_0000_0000,
                0xFFFF_FFFF_0000_0001,
            ];
            let mut acc = Self::ONE;
            let mut base = self;
            for limb in exp {
                for bit in 0..64 {
                    if (limb >> bit) & 1 == 1 {
                        acc = acc.mul(base);
                    }
                    base = base.sqr();
                }
            }
            acc
        }
    }

    // a = -3 Jacobian doubling (dbl-2001-b)
    fn p256_dbl(x1: PFe, y1: PFe, z1: PFe) -> (PFe, PFe, PFe) {
        let delta = z1.sqr();
        let gamma = y1.sqr();
        let beta = x1.mul(gamma);
        let t0 = x1.sub(delta);
        let t1 = x1.add(delta);
        let m = t0.mul(t1);
        let alpha = m.add(m).add(m);
        let beta2 = beta.add(beta);
        let beta4 = beta2.add(beta2);
        let beta8 = beta4.add(beta4);
        let x3 = alpha.sqr().sub(beta8);
        let z3 = y1.add(z1).sqr().sub(gamma).sub(delta);
        let g2 = gamma.sqr();
        let g4 = g2.add(g2);
        let g4 = g4.add(g4);
        let g8 = g4.add(g4);
        let y3 = alpha.mul(beta4.sub(x3)).sub(g8);
        (x3, y3, z3)
    }

    // Mixed addition (madd-2007-bl)
    fn p256_madd(x1: PFe, y1: PFe, z1: PFe, x2: PFe, y2: PFe) -> (PFe, PFe, PFe) {
        let z1z1 = z1.sqr();
        let u2 = x2.mul(z1z1);
        let s2 = y2.mul(z1).mul(z1z1);
        let h = u2.sub(x1);
        let hh = h.sqr();
        let i = hh.add(hh);
        let i = i.add(i);
        let j = h.mul(i);
        let r = s2.sub(y1);
        let r = r.add(r);
        let v = x1.mul(i);
        let x3 = r.sqr().sub(j).sub(v).sub(v);
        let y1j = y1.mul(j);
        let y3 = r.mul(v.sub(x3)).sub(y1j).sub(y1j);
        let z3 = z1.add(h).sqr().sub(z1z1).sub(hh);
        (x3, y3, z3)
    }

    const P256_G_SIZE: usize = 1024; // w_G = 11 signed Booth -> [1G..1024G]
    let gx = PFe::to_mont(GX);
    let gy = PFe::to_mont(GY);
    let b_mont = PFe::to_mont(B_COEFF);
    let three = PFe::ONE.add(PFe::ONE).add(PFe::ONE);
    assert_eq!(gy.sqr(), gx.sqr().mul(gx).sub(three.mul(gx)).add(b_mont));

    let mut jx = vec![PFe::ZERO; P256_G_SIZE];
    let mut jy = vec![PFe::ZERO; P256_G_SIZE];
    let mut jz = vec![PFe::ONE; P256_G_SIZE];
    jx[0] = gx;
    jy[0] = gy;
    jz[0] = PFe::ONE;
    let (x2, y2, z2) = p256_dbl(gx, gy, PFe::ONE);
    jx[1] = x2;
    jy[1] = y2;
    jz[1] = z2;
    for i in 2..P256_G_SIZE {
        let (xn, yn, zn) = p256_madd(jx[i - 1], jy[i - 1], jz[i - 1], gx, gy);
        jx[i] = xn;
        jy[i] = yn;
        jz[i] = zn;
    }

    // Batch invert all 1024 Z coordinates
    let mut pref = vec![PFe::ONE; P256_G_SIZE];
    pref[0] = jz[0];
    for i in 1..P256_G_SIZE {
        pref[i] = pref[i - 1].mul(jz[i]);
    }
    let mut inv_all = pref[P256_G_SIZE - 1].pow_p_minus_2();
    for i in (0..P256_G_SIZE).rev() {
        let zi = if i == 0 { inv_all } else { inv_all.mul(pref[i - 1]) };
        inv_all = inv_all.mul(jz[i]);
        let zi2 = zi.sqr();
        let zi3 = zi2.mul(zi);
        jx[i] = jx[i].mul(zi2);
        jy[i] = jy[i].mul(zi3);
    }
    assert_eq!(jx[0].from_mont(), GX);
    assert_eq!(jy[0].from_mont(), GY);
    let last_x = jx[P256_G_SIZE - 1];
    let last_y = jy[P256_G_SIZE - 1];
    assert_eq!(
        last_y.sqr(),
        last_x.sqr().mul(last_x).sub(three.mul(last_x)).add(b_mont)
    );

    let dest = Path::new(out_dir).join("p256_table.rs");
    let mut f = BufWriter::new(File::create(dest).unwrap());
    writeln!(f, "pub const P256_G_SIZE: usize = {P256_G_SIZE};").unwrap();
    writeln!(f, "#[repr(C, align(64))]").unwrap();
    writeln!(
        f,
        "pub struct P256GTable64(pub [([u64; 4], [u64; 4]); P256_G_SIZE]);"
    )
    .unwrap();
    writeln!(f, "pub static P256_G_11BIT_64: P256GTable64 = P256GTable64([").unwrap();
    for i in 0..P256_G_SIZE {
        let x = jx[i].0;
        let y = jy[i].0;
        writeln!(
            f,
            "    ([{:#018x}, {:#018x}, {:#018x}, {:#018x}], [{:#018x}, {:#018x}, {:#018x}, {:#018x}]),",
            x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]
        )
        .unwrap();
    }
    writeln!(f, "]);").unwrap();

    // 5x52 Montgomery (R = 2^260) table for x86_64 AVX-512 IFMA: x_52 = (x * R260) mod p
    let r260_mont = PFe::to_mont(R260);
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
    writeln!(f, "#[cfg(target_arch = \"x86_64\")]").unwrap();
    writeln!(f, "#[repr(C, align(64))]").unwrap();
    writeln!(
        f,
        "pub struct P256GTable52(pub [[u64; 10]; P256_G_SIZE]);"
    )
    .unwrap();
    writeln!(f, "#[cfg(target_arch = \"x86_64\")]").unwrap();
    writeln!(f, "pub static P256_G_11BIT_52: P256GTable52 = P256GTable52([").unwrap();
    for i in 0..P256_G_SIZE {
        // jx[i] is x * R256; jx[i].mul(r260_mont).from_mont() = (x * R256 * R260 * R256 * R256^-1) * R256^-1 = x * R260 mod p!
        let x52 = to52(jx[i].mul(r260_mont).from_mont());
        let y52 = to52(jy[i].mul(r260_mont).from_mont());
        writeln!(
            f,
            "    [{:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}, {:#015x}],",
            x52[0], x52[1], x52[2], x52[3], x52[4], y52[0], y52[1], y52[2], y52[3], y52[4]
        )
        .unwrap();
    }
    writeln!(f, "]);").unwrap();
}
