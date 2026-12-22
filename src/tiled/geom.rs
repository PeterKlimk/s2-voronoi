//! Exact visibility predicate and spatial ordering.
use robust::{orient3d, Coord3D};

pub(super) type D3 = [f64; 3];
/// Set on `v[0]` while a triangle is being removed.
pub(super) const DEAD: u32 = 1 << 31;

#[inline]
pub(super) fn sub(a: D3, b: D3) -> D3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub(super) fn cross(a: D3, b: D3) -> D3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
pub(super) fn dot(a: D3, b: D3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub(super) fn unit(p: [f32; 3]) -> D3 {
    let q = [p[0] as f64, p[1] as f64, p[2] as f64];
    let s = 1.0 / dot(q, q).sqrt();
    [q[0] * s, q[1] * s, q[2] * s]
}

/// Exact side of `q` relative to the plane through `a, b, c`: positive when
/// `q` is on the side from which they appear counterclockwise.
pub(super) fn side(a: D3, b: D3, c: D3, q: D3) -> f64 {
    let k = |p: D3| Coord3D {
        x: p[0],
        y: p[1],
        z: p[2],
    };
    -orient3d(k(a), k(b), k(c), k(q))
}

/// Offset between two sites, and its largest component.
#[derive(Clone, Copy)]
pub(super) struct Spoke {
    d: D3,
    m: f64,
}

impl Spoke {
    #[inline]
    pub(super) fn new(from: D3, to: D3) -> Self {
        let d = sub(to, from);
        let m = d[0].abs().max(d[1].abs()).max(d[2].abs());
        Spoke { d, m }
    }
}

/// Unchecked access for indices that a `Hull` made itself.
///
/// # Safety
/// `i` must be in bounds.
#[inline(always)]
pub(super) unsafe fn at<T>(s: &[T], i: u32) -> &T {
    debug_assert!((i as usize) < s.len());
    s.get_unchecked(i as usize)
}

/// Ask for `s[i]` to be brought into the cache.
#[inline(always)]
pub(super) fn prefetch<T>(s: &[T], i: usize) {
    #[cfg(target_arch = "x86_64")]
    if i < s.len() {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        // SAFETY: in bounds, and a prefetch has no effect but on speed.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(s.as_ptr().add(i).cast()) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (s, i);
}

/// Hull facet. `n` is its outward normal, so `n / |n|` is the Voronoi vertex.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(super) struct Tri {
    pub(super) n: D3,
    pub(super) d: f64,
    /// Forward error bound on `n . q - d` for unit `q`.
    pub(super) err: f64,
    pub(super) v: [u32; 3],
    /// Opposite half-edges, encoded `4 * triangle + edge`.
    pub(super) a: [u32; 3],
}

impl Tri {
    /// Placeholder to be overwritten by `set`.
    pub(super) const EMPTY: Self = Tri {
        n: [0.0; 3],
        d: 0.0,
        err: 0.0,
        v: [0; 3],
        a: [0; 3],
    };

    /// Make this the facet `v` with links `a`, where `v[0]` is at `x` and `e`
    /// and `f` lead from there to the other two corners.
    ///
    /// Fields are stored one by one, in place. Returning a `Tri` by value may
    /// have it assembled on the stack and copied by wide loads that stall on
    /// the narrow stores.
    #[inline]
    pub(super) fn set(&mut self, v: [u32; 3], a: [u32; 3], x: D3, e: &Spoke, f: &Spoke) {
        let n = cross(e.d, f.d);
        [self.v[0], self.v[1], self.v[2]] = v;
        [self.a[0], self.a[1], self.a[2]] = a;
        [self.n[0], self.n[1], self.n[2]] = n;
        self.d = dot(n, x);
        // u = 2^-53. |dn|_1 <= 24u|e||f| and |q - x|_inf <= 2; the two dots
        // and the subtraction add <= 7u|n|_1. Constants are rounded up.
        self.err = 1.45e-14 * e.m * f.m;
    }

    /// Slot of a finished facet that has none yet.
    pub(super) const NO_SLOT: u32 = u32::MAX;

    /// Replace the plane by the Voronoi vertex and an empty output slot. Tiles
    /// sharing the facet may round the vertex a little differently.
    #[inline]
    pub(super) fn finish(&mut self) {
        let s = 1.0 / dot(self.n, self.n).sqrt();
        self.n = self.n.map(|x| (x * s) as f32 as f64);
        self.set_slot(Self::NO_SLOT);
    }

    /// Vertex of a finished facet.
    #[inline]
    pub(super) fn vertex(&self) -> [f32; 3] {
        self.n.map(|x| x as f32)
    }

    /// Output slot of a finished facet.
    #[inline]
    pub(super) fn slot(&self) -> u32 {
        self.d.to_bits() as u32
    }

    #[inline]
    pub(super) fn set_slot(&mut self, slot: u32) {
        self.d = f64::from_bits(slot as u64);
    }

    /// Whether point `q` (global id `g`) lies strictly outside this facet.
    #[inline]
    pub(super) fn sees(&self, p: &[D3], gid: &[u32], q: &D3, g: u32) -> bool {
        let s = self.n[0] * q[0] + self.n[1] * q[1] + self.n[2] * q[2] - self.d;
        if s > self.err {
            return true;
        }
        if s < -self.err {
            return false;
        }
        self.sees_exact(p, gid, *q, g)
    }

    /// Value usable for ranking violators, `None` if certainly not visible.
    #[inline]
    pub(super) fn violation(&self, q: D3) -> Option<f64> {
        let s = dot(self.n, q) - self.d;
        (s >= -self.err).then_some(s)
    }

    /// Exact sign, with ties broken by moving points radially outward by
    /// symbolic amounts that decrease with global id. That decides nothing for
    /// sites on a great circle, which are moved outward from a point inside the
    /// hull instead. The rule depends only on the four sites and the empty side
    /// of their circle, so every tile resolves a cocircular set identically.
    #[cold]
    #[inline(never)]
    fn sees_exact(&self, p: &[D3], gid: &[u32], q: D3, g: u32) -> bool {
        let c = self.v.map(|i| p[(i & !DEAD) as usize]);
        let s = side(c[0], c[1], c[2], q);
        if s != 0.0 {
            return s > 0.0;
        }
        let ids = self.v.map(|i| gid[(i & !DEAD) as usize]);
        let mut order = [(ids[0], 0), (ids[1], 1), (ids[2], 2), (g, 3)];
        order.sort_unstable();
        let mut centre = [0.0; 3];
        if side(c[0], c[1], c[2], centre) == 0.0 {
            // Some axis leaves the plane, on the inside in one direction.
            for k in 0..3 {
                let mut x = [0.0; 3];
                x[k] = 1.0;
                let s = side(c[0], c[1], c[2], x);
                if s != 0.0 {
                    x[k] = -s.signum();
                    centre = x;
                    break;
                }
            }
        }
        for (_, k) in order {
            if k == 3 {
                // Outward is away from the facet's inside only if the centre
                // is on that side.
                let d = -side(c[0], c[1], c[2], centre);
                if d != 0.0 {
                    return d > 0.0;
                }
                continue;
            }
            // Raising vertex k moves the plane at q by its barycentric weight.
            let w = -side(q, c[(k + 1) % 3], c[(k + 2) % 3], centre);
            if w != 0.0 {
                return w < 0.0;
            }
        }
        false
    }
}

/// One Hilbert step over 4 bits of each coordinate: by orientation, then
/// `x << 4 | y`, giving `next orientation << 8 | 8 key bits`.
const STEP: [[u16; 256]; 4] = {
    let mut table = [[0; 256]; 4];
    let mut i = 0;
    while i < 1024 {
        let (mut key, mut swap, mut flip) = (0, (i >> 8) & 1, i >> 9);
        let mut bit = 4;
        while bit > 0 {
            bit -= 1;
            let (bx, by) = ((i >> (4 + bit)) & 1, (i >> bit) & 1);
            let t = (bx ^ by) & swap;
            let (bx, by) = (bx ^ t ^ flip, by ^ t ^ flip);
            key = (key << 2) | ((3 * bx) ^ by);
            flip ^= bx & (by ^ 1);
            swap ^= by ^ 1;
        }
        table[i >> 8][i & 255] = ((flip << 1 | swap) << 8 | key) as u16;
        i += 1;
    }
    table
};

/// 32-bit Hilbert index of 16-bit grid coordinates.
#[inline]
fn hilbert(x: u32, y: u32) -> u32 {
    let (mut key, mut state) = (0, 0);
    for shift in [12, 8, 4, 0] {
        let cell = ((x >> shift) & 15) << 4 | ((y >> shift) & 15);
        let step = STEP[state & 3][cell as usize] as u32;
        key = key << 8 | (step & 255);
        state = (step >> 8) as usize;
    }
    key
}

/// Curve cells per unit of a cube-face coordinate, which spans -1 to 1.
pub(super) const CELLS_PER_UNIT: f64 = 8192.0;
/// Bits of a cell's position along one axis.
pub(super) const CELL_BITS: u32 = 14;

/// Whether `p` is within `margin` cells of the border of its cell, when there
/// are `scale` cells per unit.
#[inline]
pub(super) fn near_cell_border(p: D3, scale: f64, margin: f64) -> bool {
    let a = p.map(f64::abs);
    let k = if a[0] >= a[1] && a[0] >= a[2] {
        0
    } else if a[1] >= a[2] {
        1
    } else {
        2
    };
    let s = scale / a[k];
    let near = |t: f64| {
        // Truncation is flooring here, since the sum is never negative.
        let x = t * s + scale;
        let f = x - x as i64 as f64;
        f <= margin || f >= 1.0 - margin
    };
    near(p[(k + 1) % 3]) | near(p[(k + 2) % 3])
}

/// 31-bit cube-face Hilbert key.
#[inline]
pub(super) fn hilbert_key(p: [f32; 3]) -> u32 {
    let a = p.map(f32::abs);
    let (f, u, v) = if a[0] >= a[1] && a[0] >= a[2] {
        (p[0] < 0.0, p[1] / a[0], p[2] / a[0])
    } else if a[1] >= a[2] {
        (p[1] < 0.0, p[0] / a[1], p[2] / a[1])
    } else {
        (p[2] < 0.0, p[0] / a[2], p[1] / a[2])
    };
    let axis = if a[0] >= a[1] && a[0] >= a[2] {
        0
    } else if a[1] >= a[2] {
        1
    } else {
        2
    };
    let q = |t: f32| (((t + 1.0) * 8192.0) as u32).min(16383);
    let (x, y) = (q(u), q(v));
    // Two leading zero bits leave the curve's orientation unchanged.
    (2 * axis + f as u32) << 28 | hilbert(x, y)
}
