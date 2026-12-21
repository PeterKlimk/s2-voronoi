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
    /// `None` if a finite triangle is not strictly counterclockwise.
    #[inline]
    pub fn new(p: &[P2], v: [u32; 3], a: [u32; 3]) -> Option<Self> {
        let o = p[v[0] as usize];
        let up = |m: f64| ((m * (1.0 + 1e-6)) as f32).max(1e-30);
        if v[1] == INF || v[2] == INF {
            let e = if v[2] == INF {
                sub(p[v[1] as usize], o)
            } else {
                sub(o, p[v[2] as usize])
            };
            let m = -up(e[0].abs().max(e[1].abs()));
            let n = [-e[1], e[0], 0.0];
            return Some(Tri { n, m, v, a });
        }
        let (pb, pc) = (p[v[1] as usize], p[v[2] as usize]);
        let (b, c) = (sub(pb, o), sub(pc, o));
        let (bl, cl) = (dot(b, b), dot(c, c));
        let m = (b[0].abs().max(b[1].abs())).max(c[0].abs().max(c[1].abs()));
        let area = b[0] * c[1] - b[1] * c[0];
        if area <= 1e-15 * m * m && orient(o, pb, pc) <= 0.0 {
            return None;
        }
        let n = [bl * c[1] - b[1] * cl, b[0] * cl - bl * c[0], -area];
        let m = up(m);
        Some(Tri { n, m, v, a })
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
        let d = sub(q, p[(self.v[0] & !DEAD) as usize]);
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

/// 32-bit Hilbert index of 16-bit grid coordinates.
#[inline]
pub fn hilbert(x: u32, y: u32) -> u32 {
    let (mut key, mut swap, mut flip) = (0u32, 0u32, 0u32);
    for bit in (0..16).rev() {
        let (bx, by) = ((x >> bit) & 1, (y >> bit) & 1);
        let t = (bx ^ by) & swap;
        let (bx, by) = (bx ^ t ^ flip, by ^ t ^ flip);
        key = (key << 2) | ((3 * bx) ^ by);
        flip ^= bx & (by ^ 1);
        swap ^= by ^ 1;
    }
    key
}
