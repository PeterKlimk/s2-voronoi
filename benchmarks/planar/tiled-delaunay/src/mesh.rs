//! Incremental planar Delaunay triangulation closed by ghost triangles.
use crate::geom::*;

#[derive(Default)]
pub struct Mesh {
    pub p: Vec<P2>,
    pub gid: Vec<u32>,
    pub tri: Vec<Tri>,
    /// Triangles created by the most recent insertion.
    pub fresh: Vec<u32>,
    last: u32,
    stack: Vec<u32>,
    horizon: Vec<(u32, u32, u32)>,
}

impl Mesh {
    /// Forget all points but keep the allocations.
    pub fn clear(&mut self) {
        self.p.clear();
        self.gid.clear();
        self.tri.clear();
        self.stack.clear();
        self.last = 0;
    }

    /// Start from three points; false if they are collinear.
    pub fn seed(&mut self, s: [usize; 3]) -> bool {
        let p = &self.p;
        let turn = orient(p[s[0]], p[s[1]], p[s[2]]);
        if turn == 0.0 {
            return false;
        }
        let [a, mut b, mut c] = s.map(|i| i as u32);
        if turn < 0.0 {
            (b, c) = (c, b);
        }
        for v in [[a, b, c], [b, a, INF], [c, b, INF], [a, c, INF]] {
            let spoke = |x: u32| match x {
                INF => [0.0; 2],
                x => sub(p[x as usize], p[v[0] as usize]),
            };
            let mut t = Tri::EMPTY;
            if !t.set(p, v, [0; 3], spoke(v[1]), spoke(v[2])) {
                return false;
            }
            self.tri.push(t);
        }
        for i in 0..12 {
            for j in 0..12 {
                let (s, t) = (self.tri[i / 3].v, self.tri[j / 3].v);
                if i / 3 != j / 3
                    && s[(i % 3 + 1) % 3] == t[j % 3]
                    && t[(j % 3 + 1) % 3] == s[i % 3]
                {
                    self.tri[i / 3].a[i % 3] = (4 * (j / 3) + j % 3) as u32;
                }
            }
        }
        true
    }

    #[inline]
    fn sees(&self, t: u32, i: usize) -> bool {
        // SAFETY: callers pass live triangles.
        unsafe { at(&self.tri, t) }.sees(&self.p, &self.gid, self.p[i], self.gid[i])
    }

    /// Walk to a triangle in conflict with point `i`. Inexact steering is
    /// harmless: the conflict test is exact and a scan backs it up.
    #[inline]
    fn locate(&self, i: usize) -> Option<u32> {
        let q = self.p[i];
        let (mut t, mut from) = (self.last, 3u32);
        for _ in 0..4096 {
            if self.sees(t, i) {
                return Some(t);
            }
            // SAFETY: links and finite vertices always refer to existing entries.
            let tri = unsafe { at(&self.tri, t) };
            let mut next = 3;
            if tri.is_ghost() {
                next = self.around_hull(tri, q, from);
            } else {
                let mut best = 0.0;
                for e in 0..3u32 {
                    if e != from {
                        let x = unsafe { *at(&self.p, tri.v[e as usize]) };
                        let y = unsafe { *at(&self.p, tri.v[(e as usize + 1) % 3]) };
                        let (u, w) = (sub(y, x), sub(q, x));
                        let s = u[0] * w[1] - u[1] * w[0];
                        if s < best {
                            (best, next) = (s, e);
                        }
                    }
                }
            }
            if next == 3 {
                break;
            }
            let h = tri.a[next as usize];
            (t, from) = (h >> 2, h & 3);
        }
        self.scan(i)
    }

    /// Edge by which to leave a ghost that does not conflict with `q`.
    #[cold]
    fn around_hull(&self, tri: &Tri, q: P2, from: u32) -> u32 {
        let k = tri.v.iter().position(|&v| v == INF).unwrap() as u32;
        let x = self.p[tri.v[(k as usize + 1) % 3] as usize];
        let y = self.p[tri.v[(k as usize + 2) % 3] as usize];
        let (u, w) = (sub(y, x), sub(q, x));
        let inside = u[0] * w[1] - u[1] * w[0] < 0.0;
        let along = if 2.0 * dot(u, w) > dot(u, u) {
            (k + 2) % 3
        } else {
            k
        };
        match (k + 1) % 3 {
            edge if inside && edge != from => edge,
            _ if along != from => along,
            _ => 3,
        }
    }

    #[cold]
    fn scan(&self, i: usize) -> Option<u32> {
        (0..self.tri.len() as u32).find(|&t| self.sees(t, i))
    }

    /// Insert `p[i]`; false if it coincides with another point, after which
    /// the mesh must be discarded.
    #[inline]
    pub fn insert(&mut self, i: usize, hint: Option<u32>) -> bool {
        let Some(t) = hint.or_else(|| self.locate(i)) else {
            return false;
        };
        let (q, g) = (self.p[i], self.gid[i]);
        self.fresh.clear();
        self.horizon.clear();
        let first = &mut self.tri[t as usize];
        self.stack.extend([first.a[2], first.a[1], first.a[0]]);
        first.v[0] |= DEAD;
        self.fresh.push(t);
        // Depth-first in edge order, so the horizon comes out as a CCW loop.
        while let Some(mut h) = self.stack.pop() {
            loop {
                let e = (h & 3) as usize;
                // SAFETY: links always refer to existing triangles.
                let tri = unsafe { self.tri.get_unchecked_mut((h >> 2) as usize) };
                if tri.v[0] & DEAD != 0 {
                    break;
                }
                if !tri.sees(&self.p, &self.gid, q, g) {
                    self.horizon.push((h, tri.v[(e + 1) % 3], tri.v[e]));
                    break;
                }
                tri.v[0] |= DEAD;
                self.fresh.push(h >> 2);
                self.stack.push(tri.a[(e + 2) % 3]);
                h = tri.a[(e + 1) % 3];
            }
        }
        // A cavity of k triangles has k + 2 sides, so its storage is all reused.
        let m = self.horizon.len();
        if m < 3 || self.fresh.len() > m {
            return false;
        }
        while self.fresh.len() < m {
            self.fresh.push(self.tri.len() as u32);
            self.tri.push(Tri::EMPTY);
        }
        // Consecutive triangles share a spoke, so each is computed once.
        let spoke = |v: u32| match v {
            INF => [0.0; 2],
            // SAFETY: a finite vertex of an existing triangle.
            v => sub(unsafe { *at(&self.p, v) }, q),
        };
        let mut prev = self.fresh[m - 1];
        let mut from = spoke(self.horizon[0].1);
        for (j, &(h, a, b)) in self.horizon.iter().enumerate() {
            let me = self.fresh[j];
            let next = self.fresh[if j + 1 == m { 0 } else { j + 1 }];
            let adj = [4 * prev + 2, h, 4 * next];
            let to = spoke(b);
            if !self.tri[me as usize].set(&self.p, [i as u32, a, b], adj, from, to) {
                return false;
            }
            self.tri[(h >> 2) as usize].a[(h & 3) as usize] = 4 * me + 1;
            prev = me;
            from = to;
        }
        self.last = self.fresh[0];
        true
    }
}
