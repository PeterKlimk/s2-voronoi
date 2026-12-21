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
pub mod verify;

use geom::*;
use hull::Hull;
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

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

struct Index {
    /// Sites nearest 26 spread directions; they close every tile's hull.
    anchors: Vec<u32>,
    /// Input index by global id, and unit positions by global id.
    site: Vec<u32>,
    pos: Vec<D3>,
    levels: Vec<Vec<Node>>,
}

impl Index {
    fn new(points: &[[f32; 3]]) -> Result<Self, String> {
        let n = points.len();
        const BUCKETS: usize = 6 << 10;
        const SHIFT: u32 = 32 + 18;
        let chunk = n.div_ceil(64);
        let keys: Vec<u64> = points
            .par_iter()
            .enumerate()
            .map(|(i, &p)| {
                let l = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
                if (l - 1.0).abs() < 1e-3 {
                    ((hilbert_key(p) as u64) << 32) | i as u64
                } else {
                    u64::MAX
                }
            })
            .collect();
        if keys.par_iter().any(|&k| k == u64::MAX) {
            return Err("sites must be finite unit vectors".into());
        }
        let mut starts: Vec<Vec<usize>> = keys
            .par_chunks(chunk)
            .map(|c| {
                let mut h = vec![0; BUCKETS];
                c.iter().for_each(|k| h[(k >> SHIFT) as usize] += 1);
                h
            })
            .collect();
        let mut bounds = vec![0; BUCKETS + 1];
        let mut at = 0;
        for b in 0..BUCKETS {
            bounds[b] = at;
            for h in &mut starts {
                at += std::mem::replace(&mut h[b], at);
            }
        }
        bounds[BUCKETS] = n;
        let mut sorted: Vec<u64> = Vec::with_capacity(n);
        let out = Out(sorted.as_mut_ptr());
        keys.par_chunks(chunk).zip(starts).for_each(|(c, mut h)| {
            let out = &out;
            for &k in c {
                let b = (k >> SHIFT) as usize;
                // SAFETY: histogram offsets partition 0..n.
                unsafe { out.put(h[b], k) };
                h[b] += 1;
            }
        });
        // SAFETY: every slot was written exactly once above.
        unsafe { sorted.set_len(n) };
        let mut rest = &mut sorted[..];
        let mut buckets = Vec::new();
        for w in bounds.windows(2) {
            let (head, tail) = rest.split_at_mut(w[1] - w[0]);
            if head.len() > 1 {
                buckets.push(head);
            }
            rest = tail;
        }
        buckets.into_par_iter().for_each(|b| {
            if b.len() > 50_000 {
                b.par_sort_unstable()
            } else {
                b.sort_unstable()
            }
        });
        let site: Vec<u32> = sorted.par_iter().map(|&k| k as u32).collect();
        let pos: Vec<D3> = site.par_iter().map(|&i| unit(points[i as usize])).collect();

        let mut levels = vec![pos
            .par_chunks(LEAF)
            .map(|c| {
                let m = c
                    .iter()
                    .fold([0.0; 3], |a, p| [a[0] + p[0], a[1] + p[1], a[2] + p[2]]);
                let m = m.map(|x| x / c.len() as f64);
                let r = c.iter().fold(0.0f64, |r, &p| r.max(dist(p, m)));
                Node {
                    c: m,
                    r: r * (1.0 + 1e-12) + 1e-15,
                }
            })
            .collect::<Vec<Node>>()];
        while levels.last().unwrap().len() > FAN {
            let up = levels
                .last()
                .unwrap()
                .par_chunks(FAN)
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
                .collect();
            levels.push(up);
        }
        let mut ix = Index {
            anchors: Vec::new(),
            site,
            pos,
            levels,
        };
        for k in (0..27).filter(|&k| k != 13) {
            let d = [k % 3, k / 3 % 3, k / 9].map(|x| x as f64 - 1.0);
            ix.anchors.push(ix.extreme(d));
        }
        ix.anchors.sort_unstable();
        ix.anchors.dedup();
        Ok(ix)
    }

    /// Global id of the site farthest in direction `d`.
    fn extreme(&self, d: D3) -> u32 {
        let len = dot(d, d).sqrt();
        let (mut best, mut value) = (0, f64::NEG_INFINITY);
        let mut st = Vec::new();
        self.roots(&mut st);
        while let Some((l, i)) = st.pop() {
            let b = self.levels[l as usize][i as usize];
            if dot(d, b.c) + len * b.r <= value {
                continue;
            }
            if l > 0 {
                self.children(l, i, &mut st);
                continue;
            }
            let lo = i as usize * LEAF;
            for g in lo..(lo + LEAF).min(self.pos.len()) {
                let s = dot(d, self.pos[g]);
                if s > value {
                    (best, value) = (g as u32, s);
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
    /// collecting nothing, if there are more than `MAX_LEAF_LOADS`.
    fn near(
        &self,
        a: Node,
        h: f64,
        own: (usize, usize),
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
                if out.len() - base > MAX_LEAF_LOADS {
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
                    && t.sees(&hull.p, &hull.gid, self.pos[g as usize], g)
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
struct Tile {
    vertices: Vec<[f32; 3]>,
    loops: Vec<u32>,
    lens: Vec<u32>,
    /// Facets owned by other tiles, by key and smallest global id.
    foreign: Vec<(FacetKey, u32)>,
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
    scratch: &mut Scratch,
) -> Result<Tile, String> {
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
    anchors.sort_unstable();
    // Every 64th site along the curve, then every 8th, then the rest. Plain
    // curve order works at a ragged front, whose slivers are soon replaced.
    for step in [64, 8, 1] {
        for i in (0..own).step_by(step) {
            let done = step < 64 && i % (8 * step) == 0;
            if !done && anchors.binary_search(&i).is_err() && !h.insert(i, None) {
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
        let margin: Vec<f64> = (leaves.0..leaves.1)
            .map(|l| {
                let a = ix.levels[0][l];
                let m = MARGIN * a.r;
                found.clear();
                if !ix.near(a, m, leaves, &mut st, &mut found) {
                    return -1.0;
                }
                let reach = (a.r + m) * (1.0 + 1e-12);
                for &f in &found {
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
                m * m
            })
            .collect();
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
            let tri = h.tri[t as usize];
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
            if let Some(g) = ix.violator(h, &tri, leaves, &mut st) {
                let i = push(h, g as usize);
                h.insert(i, Some(t));
                todo.extend_from_slice(&h.fresh);
            }
        }
    }

    // The tile holding a facet's smallest global id owns it.
    let mine = |v: u32| (v as usize) < own;
    let mut tile = Tile {
        vertices: Vec::with_capacity(2 * own + 1024),
        loops: Vec::with_capacity(6 * own + 1024),
        lens: Vec::with_capacity(own),
        foreign: Vec::new(),
        shared: KeyMap::default(),
        inserted: h.p.len(),
        searched,
    };
    slot.clear();
    slot.resize(h.tri.len(), u32::MAX);
    start.clear();
    start.resize(own, u32::MAX);
    for (i, t) in h.tri.iter().enumerate() {
        let mut k = 0;
        for e in 0..3 {
            if mine(t.v[e]) {
                start[t.v[e] as usize] = (4 * i + e) as u32;
                k += 1;
            }
        }
        if k == 0 {
            continue;
        }
        if t.d <= 0.0 {
            return Err("sites do not surround the origin".into());
        }
        let next = tile.vertices.len() as u32;
        if k < 3 {
            let (id, min) = key(h, t);
            if (min as usize) < base {
                slot[i] = FOREIGN | tile.foreign.len() as u32;
                tile.foreign.push((id, min));
                continue;
            }
            tile.shared.insert(id, next);
        }
        slot[i] = next;
        let s = 1.0 / dot(t.n, t.n).sqrt();
        tile.vertices.push(t.n.map(|x| (x * s) as f32));
    }
    for &h0 in start.iter() {
        let first = tile.loops.len();
        let mut e = h0;
        loop {
            tile.loops.push(slot[(e >> 2) as usize]);
            e = h.tri[(e >> 2) as usize].a[((e & 3) as usize + 2) % 3];
            if e == h0 {
                break;
            }
        }
        tile.lens.push((tile.loops.len() - first) as u32);
    }
    Ok(tile)
}

/// Compute the spherical Voronoi diagram of distinct unit vectors.
pub fn compute(points: &[[f32; 3]]) -> Result<Diagram, String> {
    let n = points.len();
    if n < 4 {
        return Err("too few sites".into());
    }
    let ix = Index::new(points)?;
    // Independent of the thread count, and therefore so is the output order.
    let count = if n < TILE_SITES {
        1
    } else {
        (n / TILE_SITES)
            .max((n / MIN_TILE_SITES).min(16))
            .min(MAX_TILES)
    };
    let leaves = n.div_ceil(LEAF);
    let starts: Vec<usize> = (0..=count)
        .map(|b| (b * leaves / count * LEAF).min(n))
        .collect();
    let tiles = (0..count)
        .into_par_iter()
        .map_init(Scratch::default, |scratch, b| {
            build_tile(&ix, &starts, b, scratch)
        })
        .collect::<Result<Vec<Tile>, String>>()?;

    let (mut vbase, mut ibase) = (vec![0usize], vec![0usize]);
    for t in &tiles {
        vbase.push(vbase.last().unwrap() + t.vertices.len());
        ibase.push(ibase.last().unwrap() + t.loops.len());
    }
    let (nv, ni) = (*vbase.last().unwrap(), *ibase.last().unwrap());
    if nv != 2 * n - 4 || ni != 3 * nv {
        return Err(format!("Euler mismatch: {nv} vertices, {ni} incidences"));
    }
    let mut vertices = Vec::with_capacity(nv);
    let mut indices = Vec::with_capacity(ni);
    let mut cells = Vec::with_capacity(n);
    let (vp, ip, cp) = (
        Out(vertices.as_mut_ptr()),
        Out(indices.as_mut_ptr()),
        Out(cells.as_mut_ptr()),
    );
    tiles.par_iter().enumerate().try_for_each(|(b, t)| {
        let (vp, ip, cp) = (&vp, &ip, &cp);
        // SAFETY (all writes): prefix sums give each tile its own vertex and
        // index ranges, and `site` is a permutation of the cells.
        for (j, &v) in t.vertices.iter().enumerate() {
            unsafe { vp.put(vbase[b] + j, v) };
        }
        let foreign = t
            .foreign
            .iter()
            .map(|&(id, min)| {
                let o = starts.partition_point(|&s| s <= min as usize) - 1;
                let slot = tiles[o].shared.get(&id);
                Ok(vbase[o] as u32 + *slot.ok_or("tiles disagree on a facet")?)
            })
            .collect::<Result<Vec<u32>, &str>>()?;
        for (j, &x) in t.loops.iter().enumerate() {
            let id = if x & FOREIGN != 0 {
                foreign[(x & !FOREIGN) as usize]
            } else {
                vbase[b] as u32 + x
            };
            unsafe { ip.put(ibase[b] + j, id) };
        }
        let mut at = ibase[b] as u32;
        for (v, &len) in t.lens.iter().enumerate() {
            unsafe { cp.put(ix.site[starts[b] + v] as usize, (at, len)) };
            at += len;
        }
        Ok::<(), String>(())
    })?;
    // SAFETY: all tiles succeeded and filled exactly their ranges.
    unsafe {
        vertices.set_len(nv);
        indices.set_len(ni);
        cells.set_len(n);
    }
    let inserted = tiles.iter().map(|t| t.inserted).sum();
    let searched = tiles.iter().map(|t| t.searched).sum();
    Ok(Diagram {
        vertices,
        cells,
        indices,
        inserted,
        searched,
    })
}
