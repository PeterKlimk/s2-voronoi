//! Exact visibility predicate and spatial ordering.
use robust::{orient3d, Coord3D};

pub type D3 = [f64; 3];
/// Set on `v[0]` while a triangle is being removed.
pub const DEAD: u32 = 1 << 31;

#[inline]
pub fn sub(a: D3, b: D3) -> D3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn cross(a: D3, b: D3) -> D3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
pub fn dot(a: D3, b: D3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn unit(p: [f32; 3]) -> D3 {
    let q = [p[0] as f64, p[1] as f64, p[2] as f64];
    let s = 1.0 / dot(q, q).sqrt();
    [q[0] * s, q[1] * s, q[2] * s]
}

/// Exact side of `q` relative to the plane through `a, b, c`: positive when
/// `q` is on the side from which they appear counterclockwise.
pub fn side(a: D3, b: D3, c: D3, q: D3) -> f64 {
    let k = |p: D3| Coord3D {
        x: p[0],
        y: p[1],
        z: p[2],
    };
    -orient3d(k(a), k(b), k(c), k(q))
}

/// Hull facet. `n` is its outward normal, so `n / |n|` is the Voronoi vertex.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Tri {
    pub n: D3,
    pub d: f64,
    /// Forward error bound on `n . q - d` for unit `q`.
    pub err: f64,
    pub v: [u32; 3],
    /// Opposite half-edges, encoded `4 * triangle + edge`.
    pub a: [u32; 3],
}

impl Tri {
    #[inline]
    pub fn new(p: &[D3], v: [u32; 3], a: [u32; 3]) -> Self {
        let x = p[v[0] as usize];
        let e = sub(p[v[1] as usize], x);
        let f = sub(p[v[2] as usize], x);
        let n = cross(e, f);
        let m = |w: D3| w[0].abs().max(w[1].abs()).max(w[2].abs());
        // u = 2^-53. |dn|_1 <= 24u|e||f| and |q - x|_inf <= 2; the two dots
        // and the subtraction add <= 7u|n|_1. Constants are rounded up.
        let err = 7.2e-15 * m(e) * m(f) + 1.2e-15 * (n[0].abs() + n[1].abs() + n[2].abs());
        Tri {
            n,
            d: dot(n, x),
            err,
            v,
            a,
        }
    }

    /// Whether point `q` (global id `g`) lies strictly outside this facet.
    #[inline]
    pub fn sees(&self, p: &[D3], gid: &[u32], q: D3, g: u32) -> bool {
        let s = dot(self.n, q) - self.d;
        if s > self.err {
            return true;
        }
        if s < -self.err {
            return false;
        }
        self.sees_exact(p, gid, q, g)
    }

    /// Value usable for ranking violators, `None` if certainly not visible.
    #[inline]
    pub fn violation(&self, q: D3) -> Option<f64> {
        let s = dot(self.n, q) - self.d;
        (s >= -self.err).then_some(s)
    }

    /// Exact sign, with ties broken by moving points radially outward by
    /// symbolic amounts that decrease with global id. The rule depends only on
    /// the four sites, so every tile resolves a cocircular set identically.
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
        for (_, k) in order {
            if k == 3 {
                return true;
            }
            // Raising vertex k moves the plane at q by its barycentric weight.
            let w = -side(q, c[(k + 1) % 3], c[(k + 2) % 3], [0.0; 3]);
            if w != 0.0 {
                return w < 0.0;
            }
        }
        false
    }
}

/// 31-bit cube-face Hilbert key.
#[inline]
pub fn hilbert_key(p: [f32; 3]) -> u32 {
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
    let (mut key, mut swap, mut flip) = (2 * axis + f as u32, 0u32, 0u32);
    for bit in (0..14).rev() {
        let (bx, by) = ((x >> bit) & 1, (y >> bit) & 1);
        let t = (bx ^ by) & swap;
        let (bx, by) = (bx ^ t ^ flip, by ^ t ^ flip);
        key = (key << 2) | ((3 * bx) ^ by);
        flip ^= bx & (by ^ 1);
        swap ^= by ^ 1;
    }
    key
}
