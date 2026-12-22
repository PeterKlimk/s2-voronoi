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
/// Sites handled at a time when some are removed.
const REMOVE_CHUNK: usize = 32 << 10;
/// Sites searched for close pairs at a time.
const PAIR_CHUNK: usize = 16 << 10;
/// Later sites of the same cell compared one by one; the tree handles more.
const MAX_CELL_SCAN: usize = 32;
/// Finer cells are used where this many later sites share one.
const CROWD: usize = 6;

/// How many sites ahead to fetch input points.
const AHEAD: usize = 24;

/// Shared output pointer; tiles write disjoint index ranges.
pub(crate) struct Out<T>(pub(crate) *mut T);
unsafe impl<T: Send> Sync for Out<T> {}
impl<T> Out<T> {
    /// # Safety
    /// `i` must be in bounds, and written by nobody else.
    #[inline]
    pub(crate) unsafe fn put(&self, i: usize, v: T) {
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

/// Join the first `sizes[c]` elements of every chunk `c`.
fn close_gaps<T: Copy + Send + Sync>(v: &mut Vec<T>, chunk: usize, sizes: &[usize]) {
    // Chunks move down by the room in all earlier ones, so each overwrites the
    // end of its predecessor. Set aside what leaves a chunk, close up within
    // chunks, and only then put it in place.
    let mut end = 0;
    let moves: Vec<(usize, usize, Vec<T>)> = sizes
        .iter()
        .enumerate()
        .map(|(c, &size)| {
            let (start, to) = (c * chunk, end);
            end += size;
            let leaving = size.min(start - to);
            (to, size, v[start..start + leaving].to_vec())
        })
        .collect();
    v.par_chunks_mut(chunk).zip(&moves).for_each(|(v, m)| {
        if !m.2.is_empty() {
            v.copy_within(m.2.len()..m.1, 0);
        }
    });
    for (to, _, leaving) in &moves {
        v[*to..to + leaving.len()].copy_from_slice(leaving);
    }
    v.truncate(end);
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
                if let Some(&k) = b.get(j + AHEAD) {
                    prefetch(points, k as u32 as usize);
                }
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
    ///
    /// Sites of one curve cell are consecutive. A pair in different cells has
    /// both sites close to a cell border, and few sites are, so only those need
    /// the tree. The rest is one pass in memory order.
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
        // Moving by h changes a cube-face coordinate by at most sqrt(6) h. The
        // rest covers the f32 rounding of the keys.
        let mut margin = (2.45 * h + 5e-7) * CELLS_PER_UNIT;
        // Coarser cells have less border but more sites to compare. This is the
        // choice for sparse sites; crowded ones refine it.
        let mut coarse = 0;
        while margin > 0.01 && coarse < CELL_BITS {
            margin *= 0.5;
            coarse += 1;
        }
        let n = self.pos.len();
        let same = |a: usize, b: usize, coarse: u32| {
            b < n && (self.site[a] ^ self.site[b]) >> (32 + 2 * coarse) == 0
        };
        let total = AtomicUsize::new(0);
        let found: Vec<Vec<(u32, u32)>> = (0..n.div_ceil(PAIR_CHUNK))
            .into_par_iter()
            .map(|chunk| {
                let (mut st, mut near, mut pairs) = (Vec::new(), Vec::new(), Vec::new());
                let (mut block, mut starts) = (usize::MAX, Vec::new());
                let test = |a: usize, b: usize, pairs: &mut Vec<(u32, u32)>| {
                    let (i, j) = (self.site[a] as u32, self.site[b] as u32);
                    let (p, q) = (points[i as usize], points[j as usize]);
                    let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                    if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < square {
                        pairs.push((i, j));
                    }
                };
                let close = |a: usize, b: usize| {
                    let d = sub(self.pos[a], self.pos[b]);
                    dot(d, d) <= h * h
                };
                let lo = chunk * PAIR_CHUNK;
                for a in lo..(lo + PAIR_CHUNK).min(n) {
                    // Each pair is found from its first site.
                    let (mut coarse, mut margin) = (coarse, margin);
                    while same(a, a + CROWD, coarse) && coarse > 0 && margin < 0.1 {
                        coarse -= 1;
                        margin *= 2.0;
                    }
                    let mut b = a + 1;
                    while b - a <= MAX_CELL_SCAN && same(a, b, coarse) {
                        b += 1;
                    }
                    let whole = b - a <= MAX_CELL_SCAN;
                    if whole {
                        for b in a + 1..b {
                            if close(a, b) {
                                test(a, b, &mut pairs);
                            }
                        }
                        let scale = CELLS_PER_UNIT / (1u32 << coarse) as f64;
                        if !near_cell_border(self.pos[a], scale, margin) {
                            continue;
                        }
                    }
                    if total.load(Relaxed) > limit {
                        break;
                    }
                    let first = pairs.len();
                    let ball = Node {
                        c: self.pos[a],
                        r: 0.0,
                    };
                    near.clear();
                    // Sites of a block share the start of their searches.
                    let b = a / (FAN * FAN * LEAF);
                    if block != b {
                        block = b;
                        let before = (0, b * FAN * FAN);
                        self.near_block(b, h, before, &mut st, &mut starts);
                    }
                    st.clone_from(&starts);
                    self.near(ball, h, (0, a / LEAF), usize::MAX, &mut st, &mut near);
                    for &leaf in &near {
                        let lo = leaf as usize * LEAF;
                        for b in lo.max(a + 1)..(lo + LEAF).min(n) {
                            if close(a, b) && !(whole && same(a, b, coarse)) {
                                test(a, b, &mut pairs);
                            }
                        }
                    }
                    total.fetch_add(pairs.len() - first, Relaxed);
                }
                pairs
            })
            .collect();
        let count: usize = found.iter().map(Vec::len).sum();
        (count <= limit).then(|| found.concat())
    }

    /// Drop the sites with these input indices, which are ascending, and
    /// renumber the others.
    pub(super) fn remove(&mut self, dropped: &[u32]) {
        let sizes: Vec<usize> = self
            .site
            .par_chunks_mut(REMOVE_CHUNK)
            .zip(self.pos.par_chunks_mut(REMOVE_CHUNK))
            .map(|(site, pos)| {
                let mut to = 0;
                for from in 0..site.len() {
                    let i = site[from] as u32;
                    let before = dropped.partition_point(|&d| d < i);
                    if dropped.get(before) != Some(&i) {
                        site[to] = site[from] - before as u64;
                        if to != from {
                            pos[to] = pos[from];
                        }
                        to += 1;
                    }
                }
                to
            })
            .collect();
        close_gaps(&mut self.site, REMOVE_CHUNK, &sizes);
        close_gaps(&mut self.pos, REMOVE_CHUNK, &sizes);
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
            for (g, &q) in (lo..).zip(self.pos[lo..].iter().take(LEAF)) {
                let s = dist(d, q);
                if s < reach {
                    (best, reach) = (g as u32, s);
                }
            }
        }
        best
    }

    /// All nodes to start searching the whole tree from.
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

    /// Nodes from which to search for leaves outside `own` that come within
    /// `h` of anything in level 2 node `block`.
    pub(super) fn near_block(
        &self,
        block: usize,
        h: f64,
        own: (usize, usize),
        st: &mut Vec<(u32, u32)>,
        out: &mut Vec<(u32, u32)>,
    ) {
        self.roots(st);
        out.clear();
        let Some(a) = self.levels.get(2).map(|l| l[block]) else {
            out.append(st);
            return;
        };
        while let Some((l, i)) = st.pop() {
            if !self.comes_near(l, i, a, h, own) {
                continue;
            }
            if l > 1 {
                self.children(l, i, st);
            } else {
                out.push((l, i));
            }
        }
    }

    /// Whether node `i` of level `l` has leaves outside `own` and comes within
    /// `h` of node `a`.
    #[inline]
    fn comes_near(&self, l: u32, i: u32, a: Node, h: f64, own: (usize, usize)) -> bool {
        let span = FAN.pow(l);
        let lo = i as usize * span;
        if lo >= own.0 && lo + span <= own.1 {
            return false;
        }
        let b = self.levels[l as usize][i as usize];
        let reach = (a.r + b.r + h) * (1.0 + 1e-12);
        let d = sub(a.c, b.c);
        dot(d, d) <= reach * reach
    }

    /// Collect leaves outside `own` that come within `h` of node `a` and are
    /// below the nodes in `st`; false, collecting nothing, if there are more
    /// than `limit`.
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
        while let Some((l, i)) = st.pop() {
            if !self.comes_near(l, i, a, h, own) {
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

    /// The sites on the plane of facet `t`, if that passes through the origin
    /// and no site is outside it.
    #[cold]
    #[inline(never)]
    pub(super) fn rim(&self, hull: &Hull, t: &Tri) -> Option<Vec<u32>> {
        let [a, b, c] = t.v.map(|v| hull.p[v as usize]);
        if side(a, b, c, [0.0; 3]) != 0.0 {
            return None;
        }
        let mut rim = Vec::new();
        for (g, &q) in self.pos.iter().enumerate() {
            if t.violation(q).is_some() {
                let s = side(a, b, c, q);
                if s > 0.0 {
                    return None;
                }
                if s == 0.0 {
                    rim.push(g as u32);
                }
            }
        }
        Some(rim)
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
