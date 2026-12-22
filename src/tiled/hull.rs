//! Incremental 3D hull of points on the unit sphere (spherical Delaunay).
use super::geom::*;

#[derive(Default)]
pub(super) struct Hull {
    pub(super) p: Vec<D3>,
    pub(super) gid: Vec<u32>,
    pub(super) tri: Vec<Tri>,
    /// Triangles created by the most recent insertion.
    pub(super) fresh: Vec<u32>,
    last: u32,
    stack: Vec<u32>,
    horizon: Vec<(u32, u32, u32)>,
}

impl Hull {
    /// Forget all points but keep the allocations.
    pub(super) fn clear(&mut self) {
        self.p.clear();
        self.gid.clear();
        self.tri.clear();
        self.fresh.clear();
        self.stack.clear();
        self.last = 0;
    }

    /// Start from four points; false if they are coplanar.
    pub(super) fn seed(&mut self, s: [usize; 4]) -> bool {
        let p = &self.p;
        let turn = side(p[s[0]], p[s[1]], p[s[2]], p[s[3]]);
        if turn == 0.0 {
            return false;
        }
        let (b, c) = if turn > 0.0 { (2, 1) } else { (1, 2) };
        for v in [[0, b, c], [0, c, 3], [c, b, 3], [b, 0, 3]] {
            let v = v.map(|k: usize| s[k] as u32);
            let [x, y, z] = v.map(|i| p[i as usize]);
            let mut t = Tri::EMPTY;
            t.set(v, [0; 3], x, &Spoke::new(x, y), &Spoke::new(x, z));
            self.tri.push(t);
        }
        self.fresh.extend(0..4);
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
        self.tri[t as usize].sees(&self.p, &self.gid, &self.p[i], self.gid[i])
    }

    /// A facet that sees point `i`, if any does.
    #[inline]
    fn locate(&self, i: usize) -> Option<u32> {
        self.walk(self.last, i).or_else(|| self.search(i))
    }

    /// Walk toward the facet pierced by the ray through point `i`. Inexact
    /// steering is harmless: visibility is exact and a search backs it up.
    #[inline]
    fn walk(&self, start: u32, i: usize) -> Option<u32> {
        let (q, g) = (self.p[i], self.gid[i]);
        let (mut t, mut from) = (start, 3u32);
        for _ in 0..4096 {
            // SAFETY: links and vertices always refer to existing entries.
            let tri = unsafe { at(&self.tri, t) };
            if tri.sees(&self.p, &self.gid, &q, g) {
                return Some(t);
            }
            let (mut best, mut next) = (0.0, 3);
            for e in 0..3u32 {
                if e != from {
                    let x = unsafe { *at(&self.p, tri.v[e as usize]) };
                    let y = unsafe { *at(&self.p, tri.v[(e as usize + 1) % 3]) };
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
        None
    }

    /// Facets whose plane passes through the origin give a walk no direction.
    /// Sites on a great circle have such facets between them if one side of it
    /// is empty. The last point then also has facets on the other side, so
    /// start again from the one farthest from the origin.
    #[cold]
    #[inline(never)]
    fn search(&self, i: usize) -> Option<u32> {
        let height = |&t: &u32| {
            let t = &self.tri[t as usize];
            t.d / dot(t.n, t.n).sqrt()
        };
        let far = |x: &&u32, y: &&u32| height(x).total_cmp(&height(y));
        let start = self.fresh.iter().max_by(far);
        start
            .and_then(|&t| self.walk(t, i))
            .or_else(|| self.scan(i))
    }

    fn scan(&self, i: usize) -> Option<u32> {
        (0..self.tri.len() as u32).find(|&t| self.visible(t, i))
    }

    /// Insert `p[i]`, false if no facet sees it (coincident direction).
    #[inline]
    pub(super) fn insert(&mut self, i: usize, hint: Option<u32>) -> bool {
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
                // SAFETY: links always refer to existing facets.
                let tri = unsafe { self.tri.get_unchecked_mut((h >> 2) as usize) };
                if tri.v[0] & DEAD != 0 {
                    break;
                }
                if !tri.sees(&self.p, &self.gid, &q, g) {
                    self.horizon.push((h, tri.v[(e + 1) % 3], tri.v[e]));
                    break;
                }
                tri.v[0] |= DEAD;
                self.fresh.push(h >> 2);
                self.stack.push(tri.a[(e + 2) % 3]);
                h = tri.a[(e + 1) % 3];
            }
        }
        // A cavity of k facets has k + 2 sides, so its storage is all reused.
        let m = self.horizon.len();
        if m < 3 || self.fresh.len() > m {
            return false;
        }
        while self.fresh.len() < m {
            self.fresh.push(self.tri.len() as u32);
            self.tri.push(Tri::EMPTY);
        }
        // Consecutive facets share a spoke, so each is computed once.
        // SAFETY: horizon vertices belong to existing facets.
        let spoke = |v: u32| Spoke::new(q, unsafe { *at(&self.p, v) });
        let mut prev = self.fresh[m - 1];
        let mut from = spoke(self.horizon[0].1);
        for (j, &(h, a, b)) in self.horizon.iter().enumerate() {
            let me = self.fresh[j];
            let next = self.fresh[if j + 1 == m { 0 } else { j + 1 }];
            let to = spoke(b);
            let adj = [4 * prev + 2, h, 4 * next];
            self.tri[me as usize].set([i as u32, a, b], adj, q, &from, &to);
            self.tri[(h >> 2) as usize].a[(h & 3) as usize] = 4 * me + 1;
            prev = me;
            from = to;
        }
        self.last = self.fresh[0];
        true
    }
}
