//! Tiled spherical Delaunay competitor: build the convex hull of the sites and
//! read the Voronoi diagram off its facets, each vertex computed once.
//!
//! 1. Hilbert-sort sites; group runs of 16 into leaves of an implicit BVH.
//! 2. Cut the order into tiles. Each tile independently hulls its own sites, a
//!    sparse global anchor set, and nearby foreign leaves.
//! 3. Every facet touching an own site is certified against all sites, by the
//!    loaded margin or a BVH search. A violator is inserted and re-certified.
//! 4. Exact predicates with id-based tie-breaking make tiles agree, so shared
//!    facets match by key with no repair stage.
pub mod geom;
mod hull;
pub mod update;
pub mod verify;

use geom::*;
use hull::Hull;
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

const LEAF: usize = 16;
const FAN: usize = 8;
const TILE_SITES: usize = 15_000;
/// Mid-sized inputs use up to 16 smaller tiles so that they still spread out.
const MIN_TILE_SITES: usize = 5_000;
const MAX_TILES: usize = 256;
/// Loaded margin around a leaf, in leaf radii.
const MARGIN: f64 = 1.0;
/// A leaf needing more foreign leaves than this is left to the BVH search.
const MAX_LEAF_LOADS: usize = 48;
/// Likewise for a group of leaves, whose leaves are then queried one by one.
const MAX_GROUP_LOADS: usize = 96;

#[derive(Default)]
pub struct Diagram {
    pub vertices: Vec<[f32; 3]>,
    /// `(start, len)` into `indices`, by input site; loops are CCW.
    pub cells: Vec<(u32, u32)>,
    pub indices: Vec<u32>,
    pub inserted: usize,
    pub searched: usize,
}

#[derive(Default)]
pub struct KeyHasher(u64);
impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(23) ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 ^= self.0 >> 32;
    }
}
type FacetKey = (u64, u64);
type KeyMap = HashMap<FacetKey, u32, BuildHasherDefault<KeyHasher>>;

/// Shared output pointer; tiles write disjoint index ranges.
struct Out<T>(*mut T);
unsafe impl<T: Send> Sync for Out<T> {}
impl<T> Out<T> {
    #[inline]
    unsafe fn put(&self, i: usize, v: T) {
        self.0.add(i).write(v)
    }
}

#[derive(Clone, Copy)]
struct Node {
    c: D3,
    r: f64,
}

fn dist(a: D3, b: D3) -> f64 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

#[derive(Default)]
struct Index {
    /// Sites nearest 26 spread directions; they close every tile's hull.
    anchors: Vec<u32>,
    /// By global id: input index in the low half, and unit position.
    site: Vec<u64>,
    pos: Vec<D3>,
    levels: Vec<Vec<Node>>,
}

impl Index {
    /// Index `points`, reusing this index's storage. `keys` is overwritten; it
    /// is the output's cell table, whose memory is needed only later.
    fn rebuild(&mut self, points: &[[f32; 3]], keys: &mut Vec<(u32, u32)>) -> Result<(), String> {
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
        let mut starts = histograms.ok_or("sites must be finite unit vectors")?;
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
        let Index {
            site, pos, levels, ..
        } = self;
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

        let mut count = n.div_ceil(LEAF);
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
        self.anchors.clear();
        for k in (0..27).filter(|&k| k != 13) {
            let d = [k % 3, k / 3 % 3, k / 9].map(|x| x as f64 - 1.0);
            let g = self.extreme(d);
            self.anchors.push(g);
        }
        self.anchors.sort_unstable();
        self.anchors.dedup();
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
    fn near(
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
    fn violator(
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

/// High bit of a loop entry: an index into `foreign` rather than a slot.
const FOREIGN: u32 = 1 << 31;

/// Compact result of one tile. The hull itself stays in per-worker scratch, so
/// its much larger storage is recycled in cache instead of being retained.
#[derive(Default)]
struct Tile {
    vertices: Vec<[f32; 3]>,
    /// Global ids of the corners of each vertex's facet, if wanted.
    corners: Vec<[u32; 3]>,
    loops: Vec<u32>,
    lens: Vec<u32>,
    /// Facets owned by other tiles, by key and smallest global id.
    foreign: Vec<(FacetKey, u32)>,
}

/// What must outlive a tile's buffers.
#[derive(Default)]
struct Summary {
    /// Slots of owned facets that other tiles also touch.
    shared: KeyMap,
    inserted: usize,
    searched: usize,
}

#[derive(Default)]
struct Scratch {
    hull: Hull,
    slot: Vec<u32>,
    start: Vec<u32>,
}

fn key(h: &Hull, t: &Tri) -> (FacetKey, u32) {
    let mut g = t.v.map(|v| h.gid[v as usize]);
    g.sort_unstable();
    (((g[0] as u64) << 32 | g[1] as u64, g[2] as u64), g[0])
}

fn build_tile(
    ix: &Index,
    starts: &[usize],
    b: usize,
    want_corners: bool,
    scratch: &mut Scratch,
    tile: &mut Tile,
) -> Result<Summary, String> {
    let (base, end) = (starts[b], starts[b + 1]);
    let own = end - base;
    let Scratch { hull, slot, start } = scratch;
    let h = hull;
    h.clear();
    h.p.reserve(own + own / 3 + 2048);
    h.gid.reserve(own + own / 3 + 2048);
    h.tri.reserve(2 * own + own / 2 + 4096);

    // Own sites are locals 0..own; anchors and halo sites follow.
    h.p.extend_from_slice(&ix.pos[base..end]);
    h.gid.extend(base as u32..end as u32);
    let push = |h: &mut Hull, g: usize| {
        h.p.push(ix.pos[g]);
        h.gid.push(g as u32);
        h.p.len() - 1
    };
    let coincident = || String::from("coincident sites");

    // Anchors close the hull around the origin before local work starts.
    let mut anchors: Vec<usize> = ix
        .anchors
        .iter()
        .map(|&g| match g as usize {
            g if (base..end).contains(&g) => g - base,
            g => push(h, g),
        })
        .collect();
    let corner = [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    for (j, c) in corner.into_iter().enumerate() {
        let f = |i: usize| dot(h.p[i], c);
        let k = (j..anchors.len()).max_by(|&x, &y| f(anchors[x]).total_cmp(&f(anchors[y])));
        anchors.swap(j, k.ok_or("too few sites")?);
    }
    if !h.seed([anchors[0], anchors[1], anchors[2], anchors[3]]) {
        return Err("degenerate anchor sites".into());
    }
    for &i in &anchors[4..] {
        if !h.insert(i, None) {
            return Err(coincident());
        }
    }
    if h.tri.iter().any(|t| t.d <= 0.0) {
        return Err("sites do not surround the origin".into());
    }
    anchors.retain(|&i| i < own);
    // Every 64th site along the curve, then every 8th, then the rest. Plain
    // curve order works at a ragged front, whose slivers are soon replaced.
    for step in [64, 8, 1] {
        for i in (0..own).step_by(step) {
            let done = step < 64 && i % (8 * step) == 0;
            if !done && !anchors.contains(&i) && !h.insert(i, None) {
                return Err(coincident());
            }
        }
    }

    let mut searched = 0;
    if starts.len() > 2 {
        let leaves = (base / LEAF, end.div_ceil(LEAF));
        let (mut st, mut found) = (Vec::new(), Vec::new());
        // Foreign leaves, each with a bit per site inside some margin.
        let mut load: Vec<(u32, u16)> = Vec::new();
        let mut margin = Vec::with_capacity(leaves.1 - leaves.0);
        // Most groups of leaves are deep inside the tile, which one query on
        // their parent settles.
        for group in leaves.0 / FAN..leaves.1.div_ceil(FAN) {
            let span = (group * FAN).max(leaves.0)..((group + 1) * FAN).min(leaves.1);
            let nodes = &ix.levels[0][span];
            let widest = nodes.iter().fold(0.0f64, |m, a| m.max(MARGIN * a.r));
            let parent = ix.levels.get(1).map(|l| l[group]);
            found.clear();
            let settled = parent
                .is_some_and(|p| ix.near(p, widest, leaves, MAX_GROUP_LOADS, &mut st, &mut found));
            for &a in nodes {
                let m = MARGIN * a.r;
                if !settled {
                    found.clear();
                    if !ix.near(a, m, leaves, MAX_LEAF_LOADS, &mut st, &mut found) {
                        margin.push(-1.0);
                        continue;
                    }
                }
                margin.push(m * m);
                let reach = (a.r + m) * (1.0 + 1e-12);
                for &f in &found {
                    let b = ix.levels[0][f as usize];
                    let d = sub(a.c, b.c);
                    let touch = (reach + b.r) * (1.0 + 1e-12);
                    if dot(d, d) > touch * touch {
                        continue;
                    }
                    let s = f as usize * LEAF;
                    let sites = &ix.pos[s..(s + LEAF).min(ix.pos.len())];
                    let bits = sites.iter().enumerate().fold(0, |bits, (k, &q)| {
                        let d = sub(q, a.c);
                        bits | ((dot(d, d) <= reach * reach) as u16) << k
                    });
                    if bits != 0 {
                        load.push((f, bits));
                    }
                }
            }
        }
        load.sort_unstable();
        load.dedup_by(|x, kept| {
            let same = x.0 == kept.0;
            if same {
                kept.1 |= x.1;
            }
            same
        });
        for &(l, mut bits) in &load {
            while bits != 0 {
                let g = l as usize * LEAF + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if ix.anchors.binary_search(&(g as u32)).is_err() {
                    let i = push(h, g);
                    if !h.insert(i, None) {
                        return Err(coincident());
                    }
                }
            }
        }
        let mine = |v: u32| (v as usize) < own;
        let mut todo: Vec<u32> = Vec::new();
        let mut next = 0u32;
        loop {
            let t = match todo.pop() {
                Some(t) => t,
                None if (next as usize) < h.tri.len() => {
                    next += 1;
                    next - 1
                }
                None => break,
            };
            let tri = &h.tri[t as usize];
            let m = tri
                .v
                .iter()
                .filter(|&&v| mine(v))
                .fold(f64::NEG_INFINITY, |m, &v| m.max(margin[v as usize / LEAF]));
            if m == f64::NEG_INFINITY {
                continue;
            }
            // All sites inside the empty cap are within its chord diameter of
            // any corner, so a loaded margin that wide certifies the facet.
            let nn = dot(tri.n, tri.n);
            if tri.d > 0.0 && m * nn >= 4.0 * (nn - tri.d * tri.d) + 1e-14 * nn {
                continue;
            }
            searched += 1;
            if let Some(g) = ix.violator(h, tri, leaves, &mut st) {
                let i = push(h, g as usize);
                if !h.insert(i, Some(t)) {
                    return Err(coincident());
                }
                todo.extend_from_slice(&h.fresh);
            }
        }
    }

    // The tile holding a facet's smallest global id owns it.
    let mine = |v: u32| (v as usize) < own;
    let mut summary = Summary {
        inserted: h.p.len(),
        searched,
        ..Summary::default()
    };
    tile.vertices.clear();
    tile.corners.clear();
    tile.loops.clear();
    tile.lens.clear();
    tile.foreign.clear();
    tile.vertices.reserve(2 * own + 1024);
    tile.loops.reserve(6 * own + 1024);
    tile.lens.reserve(own);
    slot.clear();
    slot.resize(h.tri.len(), u32::MAX);
    start.clear();
    start.resize(own, u32::MAX);
    for (i, t) in h.tri.iter().enumerate() {
        let mut touched = false;
        for e in 0..3 {
            if mine(t.v[e]) {
                start[t.v[e] as usize] = (4 * i + e) as u32;
                touched = true;
            }
        }
        if touched && t.d <= 0.0 {
            return Err("sites do not surround the origin".into());
        }
    }
    // Rounding can put a site strictly inside the hull of others within about
    // 1e-8 of it.
    if start.contains(&u32::MAX) {
        return Err(coincident());
    }
    // Number facets as the loops first reach them, so that neighbours end up
    // close together in the output.
    for &h0 in start.iter() {
        let first = tile.loops.len();
        let mut e = h0;
        loop {
            let i = (e >> 2) as usize;
            let t = &h.tri[i];
            if slot[i] == u32::MAX {
                slot[i] = tile.vertices.len() as u32;
                let mut owned = true;
                if !t.v.iter().all(|&v| mine(v)) {
                    let (id, min) = key(h, t);
                    owned = min as usize >= base;
                    if owned {
                        summary.shared.insert(id, slot[i]);
                    } else {
                        slot[i] = FOREIGN | tile.foreign.len() as u32;
                        tile.foreign.push((id, min));
                    }
                }
                if owned {
                    let s = 1.0 / dot(t.n, t.n).sqrt();
                    tile.vertices.push(t.n.map(|x| (x * s) as f32));
                    if want_corners {
                        tile.corners.push(t.v.map(|v| h.gid[v as usize]));
                    }
                }
            }
            tile.loops.push(slot[i]);
            e = t.a[((e & 3) as usize + 2) % 3];
            if e == h0 {
                break;
            }
        }
        tile.lens.push((tile.loops.len() - first) as u32);
    }
    Ok(summary)
}

/// Output shared by all tiles. A tile can be written once the sizes of all
/// earlier ones are known; facets it shares are owned by earlier tiles.
struct Output<'a> {
    starts: &'a [usize],
    site: &'a [u64],
    vertices: Out<[f32; 3]>,
    corners: Option<Out<[u32; 3]>>,
    indices: Out<u32>,
    cells: Out<(u32, u32)>,
    /// Exact final counts of vertices and indices.
    size: (usize, usize),
    /// Per tile: first output vertex, and summary.
    done: Vec<OnceLock<(usize, Summary)>>,
    queue: Mutex<Queue>,
}

#[derive(Default)]
struct Queue {
    /// Tiles built before some earlier one, by number.
    waiting: HashMap<usize, (Tile, Summary)>,
    /// Buffers free for reuse.
    spare: Vec<Tile>,
    next: usize,
    /// Vertices and indices placed so far.
    total: (usize, usize),
}

impl Output<'_> {
    /// Hand over a built tile, and write every tile that is now placeable.
    fn finish(&self, b: usize, tile: Tile, summary: Summary) -> Result<(), String> {
        let mut ready = Vec::new();
        {
            let mut q = self.queue.lock().unwrap();
            q.waiting.insert(b, (tile, summary));
            loop {
                let b = q.next;
                let Some((tile, summary)) = q.waiting.remove(&b) else {
                    break;
                };
                let first = q.total;
                q.total = (first.0 + tile.vertices.len(), first.1 + tile.loops.len());
                q.next += 1;
                if q.total.0 > self.size.0 || q.total.1 > self.size.1 {
                    return Err("tiles produced too many facets".into());
                }
                let _ = self.done[b].set((first.0, summary));
                ready.push((b, first, tile));
            }
        }
        for (b, first, tile) in ready {
            self.write(b, first, &tile)?;
            self.queue.lock().unwrap().spare.push(tile);
        }
        Ok(())
    }

    fn write(&self, b: usize, first: (usize, usize), t: &Tile) -> Result<(), String> {
        let foreign = t
            .foreign
            .iter()
            .map(|&(id, min)| {
                let o = self.starts.partition_point(|&s| s <= min as usize) - 1;
                let owner = self.done[o].get();
                let slot = owner.and_then(|(first, s)| Some(*first as u32 + *s.shared.get(&id)?));
                slot.ok_or("tiles disagree on a facet")
            })
            .collect::<Result<Vec<u32>, &str>>()?;
        // SAFETY (all writes): the running totals give each tile its own vertex
        // and index ranges within capacity, and `site` permutes the cells.
        for (j, &v) in t.vertices.iter().enumerate() {
            unsafe { self.vertices.put(first.0 + j, v) };
        }
        if let Some(corners) = &self.corners {
            for (j, &v) in t.corners.iter().enumerate() {
                unsafe { corners.put(first.0 + j, v) };
            }
        }
        for (j, &x) in t.loops.iter().enumerate() {
            let id = if x & FOREIGN != 0 {
                foreign[(x & !FOREIGN) as usize]
            } else {
                first.0 as u32 + x
            };
            unsafe { self.indices.put(first.1 + j, id) };
        }
        let mut at = first.1 as u32;
        for (&k, &len) in self.site[self.starts[b]..].iter().zip(&t.lens) {
            unsafe { self.cells.put(k as u32 as usize, (at, len)) };
            at += len;
        }
        Ok(())
    }
}

/// Storage kept between diagrams, so that repeated calls touch no new memory.
#[derive(Default)]
pub struct Workspace {
    index: Index,
    scratch: Vec<Scratch>,
    tiles: Vec<Tile>,
}

/// Compute the spherical Voronoi diagram of distinct unit vectors.
pub fn compute(points: &[[f32; 3]]) -> Result<Diagram, String> {
    // glibc maps and unmaps each large block separately until it has seen one
    // freed. Showing it one, never touched, spares every worker that cost.
    drop(std::hint::black_box(Vec::<u8>::with_capacity(16 << 20)));
    let (mut space, mut out) = (Workspace::default(), Diagram::default());
    space.compute_into(points, &mut out)?;
    Ok(out)
}

impl Workspace {
    /// Like [`compute`], but reuse this workspace and the storage of `out`,
    /// whose contents are unspecified after an error.
    pub fn compute_into(&mut self, points: &[[f32; 3]], out: &mut Diagram) -> Result<(), String> {
        run(self, points, out, None)
    }
}

/// Compute `diagram`, and into `corners` the sites around each vertex, by
/// their rank in `space.index` and counterclockwise.
fn run(
    space: &mut Workspace,
    points: &[[f32; 3]],
    diagram: &mut Diagram,
    mut corners: Option<&mut Vec<[u32; 3]>>,
) -> Result<(), String> {
    let n = points.len();
    if n < 4 {
        return Err("too few sites".into());
    }
    let Diagram {
        vertices,
        cells,
        indices,
        inserted,
        searched,
    } = diagram;
    vertices.clear();
    indices.clear();
    space.index.rebuild(points, cells)?;
    let ix = &space.index;
    // Independent of the thread count, and therefore so is the output order.
    let count = if n < TILE_SITES {
        1
    } else {
        // Multiples of 16 share out evenly among the usual numbers of workers.
        (n / TILE_SITES)
            .next_multiple_of(16)
            .min((n / MIN_TILE_SITES).max(1))
            .min(MAX_TILES)
    };
    let leaves = n.div_ceil(LEAF);
    let starts: Vec<usize> = (0..=count)
        .map(|b| (b * leaves / count * LEAF).min(n))
        .collect();
    let (nv, ni) = (2 * n - 4, 6 * n - 12);
    vertices.reserve_exact(nv);
    indices.reserve_exact(ni);
    let out = Output {
        starts: &starts,
        site: &ix.site,
        vertices: Out(vertices.as_mut_ptr()),
        corners: corners.as_deref_mut().map(|c| {
            c.clear();
            c.reserve_exact(nv);
            Out(c.as_mut_ptr())
        }),
        indices: Out(indices.as_mut_ptr()),
        cells: Out(cells.as_mut_ptr()),
        size: (nv, ni),
        done: (0..count).map(|_| OnceLock::new()).collect(),
        queue: Mutex::new(Queue {
            spare: std::mem::take(&mut space.tiles),
            ..Queue::default()
        }),
    };
    // Workers take tiles in order, so few finished ones wait for their place.
    let next = AtomicUsize::new(0);
    let idle = Mutex::new(std::mem::take(&mut space.scratch));
    (0..rayon::current_num_threads())
        .into_par_iter()
        .with_max_len(1)
        .try_for_each(|_| {
            let mut scratch = idle.lock().unwrap().pop().unwrap_or_default();
            loop {
                let b = next.fetch_add(1, Relaxed);
                if b >= count {
                    idle.lock().unwrap().push(scratch);
                    return Ok::<(), String>(());
                }
                let mut tile = out.queue.lock().unwrap().spare.pop().unwrap_or_default();
                let summary = build_tile(
                    ix,
                    &starts,
                    b,
                    out.corners.is_some(),
                    &mut scratch,
                    &mut tile,
                )?;
                out.finish(b, tile, summary)?;
            }
        })?;

    let queue = out.queue.into_inner().unwrap();
    let total = queue.total;
    if total != (nv, ni) {
        return Err(format!("Euler mismatch: {total:?} vertices and incidences"));
    }
    let done = || out.done.iter().filter_map(OnceLock::get).map(|(_, s)| s);
    *inserted = done().map(|s| s.inserted).sum();
    *searched = done().map(|s| s.searched).sum();
    // SAFETY: all tiles succeeded and filled exactly these counts.
    unsafe {
        vertices.set_len(nv);
        indices.set_len(ni);
        if let Some(c) = corners {
            c.set_len(nv);
        }
    }
    space.tiles = queue.spare;
    space.scratch = idle.into_inner().unwrap();
    Ok(())
}
