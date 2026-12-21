//! Exact planar conflict predicate and spatial ordering.
use robust::{incircle, orient2d, Coord};

pub type P2 = [f64; 2];
/// The vertex at infinity, shared by all ghost triangles.
pub const INF: u32 = 0x3fff_ffff;
/// Set on `v[0]` while a triangle is being removed.
pub const DEAD: u32 = 1 << 31;

#[inline]
pub fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline]
pub fn dot(a: P2, b: P2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// Unchecked access for indices that a `Mesh` made itself.
///
/// # Safety
/// `i` must be in bounds.
#[inline(always)]
pub unsafe fn at<T>(s: &[T], i: u32) -> &T {
    debug_assert!((i as usize) < s.len());
    s.get_unchecked(i as usize)
}

fn c(p: P2) -> Coord<f64> {
    Coord { x: p[0], y: p[1] }
}
/// Exact: positive when `a, b, q` turn left.
pub fn orient(a: P2, b: P2, q: P2) -> f64 {
    orient2d(c(a), c(b), c(q))
}
/// Exact: positive when `q` is inside the circle of counterclockwise `t`.
pub fn in_circle(t: [P2; 3], q: P2) -> f64 {
    incircle(c(t[0]), c(t[1]), c(t[2]), c(q))
}

#[cold]
#[inline(never)]
fn turns_left(p: &[P2], v: [u32; 3]) -> bool {
    let [x, y, z] = v.map(|i| p[i as usize]);
    orient(x, y, z) > 0.0
}

#[inline]
fn round_up(m: f64) -> f32 {
    ((m * (1.0 + 1e-6)) as f32).max(1e-30)
}

/// A triangle, or a ghost whose finite edge is on the convex hull.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Tri {
    /// Conflict form about `p[v[0]]`: for offset `d`, `n . (d, |d|^2) > 0`
    /// inside the circle, or left of the hull edge for a ghost.
    pub n: [f64; 3],
    /// Largest coordinate extent, rounded up; negative marks a ghost.
    m: f32,
    /// Counterclockwise vertices; `v[0]` is never `INF`.
    pub v: [u32; 3],
    /// Opposite half-edges, encoded `4 * triangle + edge`.
    pub a: [u32; 3],
}

impl Tri {
    /// Placeholder to be overwritten by `set`.
    pub const EMPTY: Self = Tri {
        n: [0.0; 3],
        m: 0.0,
        v: [0; 3],
        a: [0; 3],
    };

    /// Make this the triangle `v` with links `a`, given the offsets `b` and `c`
    /// of `v[1]` and `v[2]` from `v[0]`. False if a finite triangle is not
    /// strictly counterclockwise.
    ///
    /// Fields are stored one by one, in place. Returning a `Tri` by value has it
    /// assembled on the stack and copied by wide loads that cannot be forwarded
    /// from the narrow stores, which made insertion a quarter slower.
    #[inline]
    pub fn set(&mut self, p: &[P2], v: [u32; 3], a: [u32; 3], b: P2, c: P2) -> bool {
        [self.v[0], self.v[1], self.v[2]] = v;
        [self.a[0], self.a[1], self.a[2]] = a;
        if v[1] == INF || v[2] == INF {
            self.set_ghost(b, c);
            return true;
        }
        let (bl, cl) = (dot(b, b), dot(c, c));
        let m = (b[0].abs().max(b[1].abs())).max(c[0].abs().max(c[1].abs()));
        let area = b[0] * c[1] - b[1] * c[0];
        if area <= 1e-15 * m * m && !turns_left(p, v) {
            return false;
        }
        self.n[0] = bl * c[1] - b[1] * cl;
        self.n[1] = b[0] * cl - bl * c[0];
        self.n[2] = -area;
        self.m = round_up(m);
        true
    }

    #[cold]
    #[inline(never)]
    fn set_ghost(&mut self, b: P2, c: P2) {
        let e = if self.v[2] == INF { b } else { [-c[0], -c[1]] };
        self.m = -round_up(e[0].abs().max(e[1].abs()));
        self.n = [-e[1], e[0], 0.0];
    }

    #[inline]
    pub fn is_ghost(&self) -> bool {
        self.m < 0.0
    }

    /// Conflict value of `q` and a forward error bound on it.
    ///
    /// With u = 2^-53, extent m and r = |dx| + |dy|, rounding in `n` and in
    /// this sum contributes at most 64u m^2 r (m + r), or 4u m r for a ghost.
    #[inline]
    pub fn value(&self, p: &[P2], q: P2) -> (f64, f64) {
        // SAFETY: `v[0]` is a finite vertex of the mesh that owns `p`.
        let d = sub(q, unsafe { *at(p, self.v[0] & !DEAD) });
        let r = d[0].abs() + d[1].abs();
        let m = self.m as f64;
        let s = self.n[0] * d[0] + self.n[1] * d[1];
        if m > 0.0 {
            (s + self.n[2] * dot(d, d), 1e-14 * m * m * r * (m + r))
        } else {
            (s, -1e-15 * m * r)
        }
    }

    /// Whether inserting `q` (global id `g`) must remove this triangle.
    #[inline]
    pub fn sees(&self, p: &[P2], gid: &[u32], q: P2, g: u32) -> bool {
        let (s, err) = self.value(p, q);
        if s > err {
            return true;
        }
        if s < -err {
            return false;
        }
        self.sees_exact(p, gid, q, g)
    }

    /// Exact decision. Cocircular ties act as if sites were lowered on the
    /// lifting paraboloid by symbolic amounts decreasing with global id, which
    /// depends only on the four sites, so all tiles agree.
    #[cold]
    #[inline(never)]
    fn sees_exact(&self, p: &[P2], gid: &[u32], q: P2, g: u32) -> bool {
        let v = [self.v[0] & !DEAD, self.v[1], self.v[2]];
        if let Some(k) = v.iter().position(|&i| i == INF) {
            let (x, y) = (p[v[(k + 1) % 3] as usize], p[v[(k + 2) % 3] as usize]);
            let s = orient(x, y, q);
            let axis = (x[0] == y[0]) as usize;
            let (lo, hi) = (x[axis].min(y[axis]), x[axis].max(y[axis]));
            return s > 0.0 || (s == 0.0 && lo < q[axis] && q[axis] < hi);
        }
        let t = v.map(|i| p[i as usize]);
        let s = in_circle(t, q);
        if s != 0.0 {
            return s > 0.0;
        }
        let mut order = [
            (gid[v[0] as usize], 0),
            (gid[v[1] as usize], 1),
            (gid[v[2] as usize], 2),
            (g, 3),
        ];
        order.sort_unstable();
        for (_, k) in order {
            if k == 3 {
                return true;
            }
            // Lowering vertex k moves the plane at q by its barycentric weight.
            let w = orient(q, t[(k + 1) % 3], t[(k + 2) % 3]);
            if w != 0.0 {
                return w < 0.0;
            }
        }
        false
    }

    /// Circumcentre offset from `v[0]` and a radius enlarged past all rounding,
    /// unless the triangle is too flat for them to be meaningful.
    ///
    /// Centre and radius are each off by at most 3kr, k = 1e-14 m^2 / area.
    #[inline]
    pub fn circle(&self) -> Option<(P2, f64)> {
        let m = self.m as f64;
        let area = -self.n[2];
        if m < 0.0 || area <= 1e-10 * m * m {
            return None;
        }
        let s = 0.5 / area;
        let c = [self.n[0] * s, self.n[1] * s];
        let grow = 1.0 + 8e-14 * m * m / area;
        Some((c, dot(c, c).sqrt() * grow))
    }

    /// Whether the circle's squared diameter is surely at most `d2`. This is
    /// `circle` without the root and division; false if at all flat.
    #[inline]
    pub fn diameter_within(&self, d2: f64) -> bool {
        let (m, area) = (self.m as f64, -self.n[2]);
        let nn = self.n[0] * self.n[0] + self.n[1] * self.n[1];
        area > 1e-6 * m * m && d2 * area * area >= 1.0025 * nn
    }

    /// Upper bound on the conflict value within `r` of offset `d` from `v[0]`,
    /// by the tangent there. Unlike the circle, it stays sharp as triangles
    /// flatten, and it is exact in form for ghosts.
    #[inline]
    pub fn tangent_bound(&self, d: P2, r: f64) -> f64 {
        let m = (self.m as f64).abs();
        let cube = if self.is_ghost() { m } else { m * m * m };
        let len = dot([self.n[0], self.n[1]], [self.n[0], self.n[1]]).sqrt();
        let reach = d[0].abs() + d[1].abs() + r;
        self.n[0] * d[0] + self.n[1] * d[1] + len * r + 1e-14 * (cube + len) * reach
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
pub fn hilbert(x: u32, y: u32) -> u32 {
    let (mut key, mut state) = (0, 0);
    for shift in [12, 8, 4, 0] {
        let cell = ((x >> shift) & 15) << 4 | ((y >> shift) & 15);
        let step = STEP[state & 3][cell as usize] as u32;
        key = key << 8 | (step & 255);
        state = (step >> 8) as usize;
    }
    key
}

#[test]
fn hilbert_visits_neighbouring_cells() {
    let mut cells: Vec<_> = (0..1u32 << 16)
        .map(|i| (hilbert(i >> 8, i & 255), (i >> 8) as i32, (i & 255) as i32))
        .collect();
    cells.sort_unstable();
    for w in cells.windows(2) {
        assert_eq!((w[0].1 - w[1].1).abs() + (w[0].2 - w[1].2).abs(), 1);
    }
}
