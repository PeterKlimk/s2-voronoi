//! Incremental 3D hull of points on the unit sphere (spherical Delaunay).
use crate::geom::*;

#[derive(Default)]
pub struct Hull {
    pub p: Vec<D3>,
    pub gid: Vec<u32>,
    pub tri: Vec<Tri>,
    /// Triangles created by the most recent insertion.
    pub fresh: Vec<u32>,
    last: u32,
    dead: Vec<u32>,
    stack: Vec<u32>,
    horizon: Vec<(u32, u32, u32)>,
}

impl Hull {
    /// Forget all points but keep the allocations.
    pub fn clear(&mut self) {
        self.p.clear();
        self.gid.clear();
        self.tri.clear();
        self.stack.clear();
        self.last = 0;
    }

    /// Start from four points; false if they are coplanar.
    pub fn seed(&mut self, s: [usize; 4]) -> bool {
        let p = &self.p;
        let turn = side(p[s[0]], p[s[1]], p[s[2]], p[s[3]]);
        if turn == 0.0 {
            return false;
        }
        let (b, c) = if turn > 0.0 { (2, 1) } else { (1, 2) };
        for v in [[0, b, c], [0, c, 3], [c, b, 3], [b, 0, 3]] {
            self.tri
                .push(Tri::new(p, v.map(|k: usize| s[k] as u32), [0; 3]));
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
    fn visible(&self, t: u32, i: usize) -> bool {
        self.tri[t as usize].sees(&self.p, &self.gid, self.p[i], self.gid[i])
    }

    /// Walk toward the facet pierced by the ray through point `i`. Inexact
    /// steering is harmless: visibility is exact and a scan backs it up.
    #[inline]
    fn locate(&self, i: usize) -> Option<u32> {
        let q = self.p[i];
        let (mut t, mut from) = (self.last, 3u32);
        for _ in 0..4096 {
            if self.visible(t, i) {
                return Some(t);
            }
            let tri = &self.tri[t as usize];
            let (mut best, mut next) = (0.0, 3);
            for e in 0..3u32 {
                if e != from {
                    let x = self.p[tri.v[e as usize] as usize];
                    let y = self.p[tri.v[(e as usize + 1) % 3] as usize];
                    let s = dot(cross(sub(y, x), sub(q, x)), x);
                    if s < best {
                        (best, next) = (s, e);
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

    #[cold]
    fn scan(&self, i: usize) -> Option<u32> {
        (0..self.tri.len() as u32).find(|&t| self.visible(t, i))
    }

    /// Insert `p[i]`, false if no facet sees it (coincident direction).
    #[inline]
    pub fn insert(&mut self, i: usize, hint: Option<u32>) -> bool {
        let Some(t) = hint.or_else(|| self.locate(i)) else {
            return false;
        };
        let (q, g) = (self.p[i], self.gid[i]);
        self.dead.clear();
        self.horizon.clear();
        let first = &mut self.tri[t as usize];
        self.stack.extend([first.a[2], first.a[1], first.a[0]]);
        first.v[0] |= DEAD;
        self.dead.push(t);
        // Depth-first in edge order, so the horizon comes out as a CCW loop.
        while let Some(h) = self.stack.pop() {
            let (t, e) = ((h >> 2) as usize, (h & 3) as usize);
            let tri = &self.tri[t];
            if tri.v[0] & DEAD != 0 {
                continue;
            }
            if tri.sees(&self.p, &self.gid, q, g) {
                self.stack.extend([tri.a[(e + 2) % 3], tri.a[(e + 1) % 3]]);
                self.tri[t].v[0] |= DEAD;
                self.dead.push(t as u32);
            } else {
                self.horizon.push((h, tri.v[(e + 1) % 3], tri.v[e]));
            }
        }
        let m = self.horizon.len();
        self.fresh.clear();
        self.fresh
            .extend_from_slice(&self.dead[..self.dead.len().min(m)]);
        while self.fresh.len() < m {
            self.fresh.push(self.tri.len() as u32);
            self.tri.push(self.tri[0]);
        }
        let mut prev = self.fresh[m - 1];
        for j in 0..m {
            let (h, a, b) = self.horizon[j];
            let me = self.fresh[j];
            let next = self.fresh[if j + 1 == m { 0 } else { j + 1 }];
            self.tri[me as usize] =
                Tri::new(&self.p, [i as u32, a, b], [4 * prev + 2, h, 4 * next]);
            self.tri[(h >> 2) as usize].a[(h & 3) as usize] = 4 * me + 1;
            prev = me;
        }
        self.last = self.fresh[0];
        true
    }
}
