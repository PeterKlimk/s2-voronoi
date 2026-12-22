//! Hilbert-sorted sites under an implicit bounding-ball tree.
use super::geom::*;
use super::hull::Hull;
use super::Error;
#[cfg(not(feature = "parallel"))]
use crate::serial as rayon;
#[cfg(not(feature = "parallel"))]
use crate::serial::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub(super) const LEAF: usize = 16;
pub(super) const FAN: usize = 8;
/// Leaves searched for close pairs at a time.
const PAIR_CHUNK: usize = 1024;

/// Shared output pointer; tiles write disjoint index ranges.
pub(super) struct Out<T>(pub(super) *mut T);
unsafe impl<T: Send> Sync for Out<T> {}
impl<T> Out<T> {
    /// # Safety
    /// `i` must be in bounds, and written by nobody else.
    #[inline]
    pub(super) unsafe fn put(&self, i: usize, v: T) {
        self.0.add(i).write(v)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Node {
    pub(super) c: D3,
    pub(super) r: f64,
}

fn dist(a: D3, b: D3) -> f64 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

#[derive(Default)]
pub(super) struct Index {
    /// Sites nearest 26 spread directions; they close every tile's hull.
    pub(super) anchors: Vec<u32>,
    /// By global id: input index in the low half, and unit position.
    pub(super) site: Vec<u64>,
    pub(super) pos: Vec<D3>,
    pub(super) levels: Vec<Vec<Node>>,
}

impl Index {
    /// Index `points`, reusing this index's storage. `keys` is overwritten; it
    /// is the output's cell table, whose memory is needed only later. Call
    /// [`Self::spread_anchors`] before building tiles.
    pub(super) fn rebuild(
        &mut self,
        points: &[[f32; 3]],
        keys: &mut Vec<(u32, u32)>,
    ) -> Result<(), Error> {
        let n = points.len();
        const BUCKETS: usize = 6 << 10;
        const SHIFT: u32 = 18;
        // Each chunk has its own histogram, so it must be worth one. Sorting
        // removes any trace of the chunking.
        let chunk = n
            .div_ceil(2 * rayon::current_num_threads())
            .max(4 * BUCKETS);
        keys.clear();
        keys.reserve_exact(n);
        let histograms: Option<Vec<Vec<u32>>> = keys.spare_capacity_mut()[..n]
            .par_chunks_mut(chunk)
            .zip(points.par_chunks(chunk))
            .enumerate()
            .map(|(c, (keys, points))| {
                let mut h = vec![0; BUCKETS];
                let mut valid = true;
                for (j, (slot, &p)) in keys.iter_mut().zip(points).enumerate() {
                    let l = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
                    let ok = (l - 1.0).abs() < 1e-3;
                    let k = if ok { hilbert_key(p) } else { 0 };
                    valid &= ok;
                    slot.write((k, (c * chunk + j) as u32));
                    h[(k >> SHIFT) as usize] += 1;
                }
                valid.then_some(h)
            })
            .collect();
        let mut starts = histograms.ok_or(Error::NotUnit)?;
        // SAFETY: the pass above wrote all n entries.
        unsafe { keys.set_len(n) };
        let mut bounds = vec![0; BUCKETS + 1];
        let mut at = 0;
        for b in 0..BUCKETS {
            bounds[b] = at as usize;
            for h in &mut starts {
                at += std::mem::replace(&mut h[b], at);
            }
        }
        bounds[BUCKETS] = n;
        let Index { site, pos, .. } = self;
        site.clear();
        site.reserve_exact(n);
        pos.clear();
        pos.reserve_exact(n);
        let (sp, pp) = (Out(site.as_mut_ptr()), Out(pos.as_mut_ptr()));
        keys.par_chunks(chunk).zip(starts).for_each(|(c, mut h)| {
            let sp = &sp;
            for &(k, i) in c {
                let slot = &mut h[(k >> SHIFT) as usize];
                // SAFETY: histogram offsets partition 0..n.
                unsafe { sp.put(*slot as usize, (k as u64) << 32 | i as u64) };
                *slot += 1;
            }
        });
        // SAFETY: every slot was written exactly once above.
        unsafe { site.set_len(n) };
        let mut buckets = Vec::with_capacity(BUCKETS);
        let mut rest = &mut site[..];
        for w in bounds.windows(2) {
            let (head, tail) = rest.split_at_mut(w[1] - w[0]);
            if !head.is_empty() {
                buckets.push((w[0], head));
            }
            rest = tail;
        }
        // Fetch positions while each bucket's order is still in cache.
        buckets.into_par_iter().for_each(|(first, b)| {
            let pp = &pp;
            if b.len() > 50_000 {
                b.par_sort_unstable()
            } else {
                b.sort_unstable()
            }
            for (j, &k) in b.iter().enumerate() {
                // SAFETY: buckets are disjoint and cover 0..n.
                unsafe { pp.put(first + j, unit(points[k as u32 as usize])) };
            }
        });
        // SAFETY: as above.
        unsafe { pos.set_len(n) };

        self.bound();
        Ok(())
    }

    /// Recompute the bounding balls of all nodes from `pos`.
    fn bound(&mut self) {
        let Index { pos, levels, .. } = self;
        let mut count = pos.len().div_ceil(LEAF);
        let mut height = 1;
        while count > FAN {
            count = count.div_ceil(FAN);
            height += 1;
        }
        levels.resize_with(height, Vec::new);
        pos.par_chunks(LEAF)
            .with_min_len(512)
            .map(|c| {
                let m = c
                    .iter()
                    .fold([0.0; 3], |a, p| [a[0] + p[0], a[1] + p[1], a[2] + p[2]]);
                let m = m.map(|x| x / c.len() as f64);
                let r2 = c.iter().fold(0.0f64, |r, &p| {
                    let d = sub(p, m);
                    r.max(dot(d, d))
                });
                Node {
                    c: m,
                    r: r2.sqrt() * (1.0 + 1e-12) + 1e-15,
                }
            })
            .collect_into_vec(&mut levels[0]);
        for l in 1..height {
            let (below, up) = levels.split_at_mut(l);
            below[l - 1]
                .par_chunks(FAN)
                .with_min_len(1024)
                .map(|c| {
                    let m = c.iter().fold([0.0; 3], |a, p| {
                        [a[0] + p.c[0], a[1] + p.c[1], a[2] + p.c[2]]
                    });
                    let m = m.map(|x| x / c.len() as f64);
                    let r = c.iter().fold(0.0f64, |r, p| r.max(dist(p.c, m) + p.r));
                    Node {
                        c: m,
                        r: r * (1.0 + 1e-12) + 1e-15,
                    }
                })
                .collect_into_vec(&mut up[0]);
        }
    }

    /// Pairs of sites whose `f32` distance is below `threshold`, by input
    /// index, or `None` if there are more than `limit`.
    pub(super) fn close_pairs(
        &self,
        points: &[[f32; 3]],
        threshold: f32,
        limit: usize,
    ) -> Option<Vec<(u32, u32)>> {
        // Unit positions are within 1e-3 of the input, and normalizing moves a
        // difference by at most its own size times that, plus rounding.
        let h = threshold as f64 * 1.01 + 1e-6;
        let square = threshold * threshold;
        let total = AtomicUsize::new(0);
        let leaves = self.levels[0].len();
        let found: Vec<Vec<(u32, u32)>> = (0..leaves.div_ceil(PAIR_CHUNK))
            .into_par_iter()
            .map(|chunk| {
                let (mut st, mut near, mut pairs) = (Vec::new(), Vec::new(), Vec::new());
                let lo = chunk * PAIR_CHUNK;
                for leaf in lo..(lo + PAIR_CHUNK).min(leaves) {
                    if total.load(Relaxed) > limit {
                        break;
                    }
                    let first = pairs.len();
                    let sites = |leaf: usize| {
                        let lo = leaf * LEAF;
                        lo..(lo + LEAF).min(self.pos.len())
                    };
                    let mut test = |a: usize, b: usize| {
                        let d = sub(self.pos[a], self.pos[b]);
                        if dot(d, d) > h * h {
                            return;
                        }
                        let (i, j) = (self.site[a] as u32, self.site[b] as u32);
                        let (p, q) = (points[i as usize], points[j as usize]);
                        let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < square {
                            pairs.push((i, j));
                        }
                    };
                    for a in sites(leaf) {
                        for b in a + 1..sites(leaf).end {
                            test(a, b);
                        }
                    }
                    // Earlier leaves have met this one already.
                    let node = self.levels[0][leaf];
                    near.clear();
                    self.near(node, h, (0, leaf + 1), usize::MAX, &mut st, &mut near);
                    for &other in &near {
                        let b = self.levels[0][other as usize];
                        let reach = (b.r + h) * (1.0 + 1e-12);
                        for a in sites(leaf) {
                            let d = sub(self.pos[a], b.c);
                            if dot(d, d) <= reach * reach {
                                sites(other as usize).for_each(|b| test(a, b));
                            }
                        }
                    }
                    total.fetch_add(pairs.len() - first, Relaxed);
                }
                pairs
            })
            .collect();
        (total.into_inner() <= limit).then(|| found.concat())
    }

    /// Drop the sites whose `kept` is false and renumber the others.
    pub(super) fn retain(&mut self, kept: &[bool], renumbered: &[u32]) {
        let mut to = 0;
        for from in 0..self.site.len() {
            let k = self.site[from];
            let i = k as u32 as usize;
            if kept[i] {
                self.site[to] = k >> 32 << 32 | renumbered[i] as u64;
                self.pos[to] = self.pos[from];
                to += 1;
            }
        }
        self.site.truncate(to);
        self.pos.truncate(to);
        self.bound();
    }

    /// Choose the anchors, which needs distinct sites.
    pub(super) fn spread_anchors(&mut self) -> Result<(), Error> {
        self.anchors.clear();
        for k in (0..27).filter(|&k| k != 13) {
            let d = [k % 3, k / 3 % 3, k / 9].map(|x| x as f64 - 1.0);
            let g = self.extreme(d);
            self.anchors.push(g);
        }
        // Three distinct sites are never collinear; with a fourth off their
        // plane the anchors span space.
        self.anchors.extend(0..3);
        self.anchors.sort_unstable();
        self.anchors.dedup();
        let at = |g: u32| self.pos[g as usize];
        let [a, b, c] = [0, 1, 2].map(|k| at(self.anchors[k]));
        let off = |g: &u32| side(a, b, c, at(*g)) != 0.0;
        if !self.anchors.iter().any(off) {
            let g = (0..self.pos.len() as u32)
                .find(off)
                .ok_or(Error::Coplanar)?;
            self.anchors.push(g);
            self.anchors.sort_unstable();
        }
        Ok(())
    }

    /// Global id of the site farthest in direction `d`. On the sphere that is
    /// the nearest site to `d`, and distance bounds prune far better.
    fn extreme(&self, d: D3) -> u32 {
        let len = dot(d, d).sqrt();
        let d = d.map(|x| x / len);
        let (mut best, mut reach) = (0, f64::INFINITY);
        let gap = |l: u32, i: u32| {
            let b = self.levels[l as usize][i as usize];
            dist(d, b.c) - b.r
        };
        let mut st = Vec::new();
        self.roots(&mut st);
        while let Some((l, i)) = st.pop() {
            if gap(l, i) >= reach {
                continue;
            }
            if l > 0 {
                // Visit the closest child first.
                let base = st.len();
                self.children(l, i, &mut st);
                st[base..].sort_unstable_by(|x, y| gap(y.0, y.1).total_cmp(&gap(x.0, x.1)));
                continue;
            }
            let lo = i as usize * LEAF;
            for g in lo..(lo + LEAF).min(self.pos.len()) {
                let s = dist(d, self.pos[g]);
                if s < reach {
                    (best, reach) = (g as u32, s);
                }
            }
        }
        best
    }

    fn roots(&self, stack: &mut Vec<(u32, u32)>) {
        stack.clear();
        let top = self.levels.len() - 1;
        stack.extend((0..self.levels[top].len()).map(|i| (top as u32, i as u32)));
    }

    fn children(&self, l: u32, i: u32, stack: &mut Vec<(u32, u32)>) {
        let lo = i as usize * FAN;
        let hi = (lo + FAN).min(self.levels[l as usize - 1].len());
        stack.extend((lo..hi).map(|c| (l - 1, c as u32)));
    }

    /// Collect leaves outside `own` that come within `h` of node `a`; false,
    /// collecting nothing, if there are more than `limit`.
    pub(super) fn near(
        &self,
        a: Node,
        h: f64,
        own: (usize, usize),
        limit: usize,
        st: &mut Vec<(u32, u32)>,
        out: &mut Vec<u32>,
    ) -> bool {
        let base = out.len();
        self.roots(st);
        while let Some((l, i)) = st.pop() {
            let span = FAN.pow(l);
            let lo = i as usize * span;
            if lo >= own.0 && lo + span <= own.1 {
                continue;
            }
            let b = self.levels[l as usize][i as usize];
            let reach = (a.r + b.r + h) * (1.0 + 1e-12);
            let d = sub(a.c, b.c);
            if dot(d, d) > reach * reach {
                continue;
            }
            if l > 0 {
                self.children(l, i, st);
            } else {
                out.push(i);
                if out.len() - base > limit {
                    out.truncate(base);
                    return false;
                }
            }
        }
        true
    }

    /// The site farthest outside facet `t`, if any site sees it. Sites in
    /// `own` leaves are already in the hull and cannot see it.
    pub(super) fn violator(
        &self,
        hull: &Hull,
        t: &Tri,
        own: (usize, usize),
        st: &mut Vec<(u32, u32)>,
    ) -> Option<u32> {
        let len = dot(t.n, t.n).sqrt();
        let c = t.n.map(|x| x / len);
        let ids = t.v.map(|v| hull.gid[v as usize]);
        let mut best = None;
        let mut value = f64::NEG_INFINITY;
        self.roots(st);
        while let Some((l, i)) = st.pop() {
            let span = FAN.pow(l);
            let first = i as usize * span;
            if first >= own.0 && first + span <= own.1 {
                continue;
            }
            // A unit site at chord D from the cap centre has `c . q = 1 - D^2/2`.
            // Bounding by distance prunes far better than bounding against the
            // facet plane, which is nearly tangent to the sphere.
            let b = self.levels[l as usize][i as usize];
            let near = (dist(c, b.c) - b.r).max(0.0) * (1.0 - 1e-12);
            let ub = len * (1.0 - 0.5 * near * near + 4e-15) - t.d;
            if ub < -t.err || ub <= value {
                continue;
            }
            if l > 0 {
                self.children(l, i, st);
                continue;
            }
            let lo = i as usize * LEAF;
            for g in lo..(lo + LEAF).min(self.pos.len()) {
                let Some(s) = t.violation(self.pos[g]) else {
                    continue;
                };
                let g = g as u32;
                if s > value
                    && !ids.contains(&g)
                    && t.sees(&hull.p, &hull.gid, &self.pos[g as usize], g)
                {
                    (best, value) = (Some(g), s);
                }
            }
        }
        best
    }
}
