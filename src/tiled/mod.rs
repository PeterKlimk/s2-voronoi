//! Tiled spherical Delaunay: build the convex hull of the sites and read the
//! Voronoi diagram off its facets, each vertex computed once.
//!
//! 1. Hilbert-sort sites; group runs of 16 into leaves of an implicit BVH.
//! 2. Cut the order into tiles. Each tile independently hulls its own sites, a
//!    sparse global anchor set, and nearby foreign leaves.
//! 3. Every facet touching an own site is certified against all sites, by the
//!    loaded margin or a BVH search. A violator is inserted and re-certified.
//! 4. Exact predicates with id-based tie-breaking make tiles agree, so shared
//!    facets match by key with no repair stage.
mod geom;
mod hull;
mod index;
#[cfg(test)]
mod tests;

#[cfg(not(feature = "parallel"))]
use crate::serial as rayon;
#[cfg(not(feature = "parallel"))]
use crate::serial::*;
use geom::*;
use hull::Hull;
pub(crate) use index::Out;
use index::{Index, FAN, LEAF};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Why a diagram could not be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Error {
    TooFew,
    NotUnit,
    Coincident,
    Coplanar,
    /// More close pairs than the given limit.
    TooManyPairs,
    /// A broken invariant.
    Internal(&'static str),
}

/// Edges shorter than this in every coordinate are always reported. Far above
/// the rounding of either end.
const SHORT: f32 = 1e-6;
const TILE_SITES: usize = 15_000;
/// Mid-sized inputs use up to 16 smaller tiles so that they still spread out.
const MIN_TILE_SITES: usize = 5_000;
const MAX_TILES: usize = 256;
/// How many sites ahead the read-out fetches a facet, and its neighbours.
const FAR: usize = 16;
const NEAR: usize = 8;
/// Loaded margin around a leaf, in leaf radii.
const MARGIN: f64 = 1.0;
/// A leaf needing more foreign leaves than this is left to the BVH search.
const MAX_LEAF_LOADS: usize = 48;
/// Likewise for a group of leaves, whose leaves are then queried one by one.
const MAX_GROUP_LOADS: usize = 96;

/// Given links between sites, by input index, decide which sites to drop, in
/// ascending order. The others are renumbered in order.
type Resolve<'a> = dyn FnMut(&[(u32, u32)]) -> Vec<u32> + 'a;

/// Sites to merge before building.
pub(crate) struct Merge<'a> {
    /// Sites closer than this are linked.
    pub threshold: f32,
    pub max_pairs: usize,
    pub resolve: &'a mut Resolve<'a>,
}

#[derive(Default)]
pub(crate) struct Options<'a> {
    pub merge: Option<Merge<'a>>,
    /// Also report edges up to this long.
    pub short: f32,
    /// Fill `Diagram::corners`.
    pub corners: bool,
}

/// Sites in here are numbered by input index, or as renumbered by a merge.
#[derive(Default)]
pub(crate) struct Diagram {
    pub vertices: Vec<[f32; 3]>,
    /// `(start, len)` into `indices`, by site; loops are CCW.
    pub cells: Vec<(u32, u32)>,
    pub indices: Vec<u32>,
    /// The three sites around each vertex, if wanted.
    pub corners: Vec<[u32; 3]>,
    /// Every cell touching either end of a possibly short edge.
    pub short: Vec<u32>,
}

#[derive(Default)]
struct KeyHasher(u64);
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

/// High bit of a loop entry: an index into `foreign` rather than a slot.
const FOREIGN: u32 = 1 << 31;

/// Compact result of one tile. The hull itself stays in per-worker scratch, so
/// its much larger storage is recycled in cache instead of being retained.
#[derive(Default)]
struct Tile {
    vertices: Vec<[f32; 3]>,
    /// Sites around each vertex, if wanted.
    corners: Vec<[u32; 3]>,
    loops: Vec<u32>,
    lens: Vec<u32>,
    /// Facets owned by other tiles, by key and smallest global id.
    foreign: Vec<(FacetKey, u32)>,
}

/// What must outlive a tile's buffers.
#[derive(Default)]
struct Summary {
    /// Sites around the ends of possibly short edges.
    short: Vec<u32>,
    /// Slots of owned facets that other tiles also touch.
    shared: KeyMap,
}

#[derive(Default)]
struct Scratch {
    hull: Hull,
    start: Vec<u32>,
}

fn key(gid: &[u32], t: &Tri) -> (FacetKey, u32) {
    let mut g = t.v.map(|v| gid[v as usize]);
    g.sort_unstable();
    (((g[0] as u64) << 32 | g[1] as u64, g[2] as u64), g[0])
}

fn build_tile(
    ix: &Index,
    starts: &[usize],
    b: usize,
    want_corners: bool,
    limit: f32,
    scratch: &mut Scratch,
    tile: &mut Tile,
) -> Result<Summary, Error> {
    let (base, end) = (starts[b], starts[b + 1]);
    let own = end - base;
    let Scratch { hull, start } = scratch;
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
        anchors.swap(j, k.ok_or(Error::TooFew)?);
    }
    if !h.seed([anchors[0], anchors[1], anchors[2], anchors[3]]) {
        // The anchors span space, so one of them is off the first three's plane.
        let k =
            (4..anchors.len()).find(|&k| h.seed([anchors[0], anchors[1], anchors[2], anchors[k]]));
        anchors.swap(3, k.ok_or(Error::Coplanar)?);
    }
    for &i in &anchors[4..] {
        if !h.insert(i, None) {
            return Err(Error::Coincident);
        }
    }
    anchors.retain(|&i| i < own);
    // Every 64th site along the curve, then every 8th, then the rest. Plain
    // curve order works at a ragged front, whose slivers are soon replaced.
    for step in [64, 8, 1] {
        for i in (0..own).step_by(step) {
            let done = step < 64 && i % (8 * step) == 0;
            if !done && !anchors.contains(&i) && !h.insert(i, None) {
                return Err(Error::Coincident);
            }
        }
    }

    if starts.len() > 2 {
        let leaves = (base / LEAF, end.div_ceil(LEAF));
        let (mut st, mut found) = (Vec::new(), Vec::new());
        // Foreign leaves, each with a bit per site inside some margin.
        let mut load: Vec<(u32, u16)> = Vec::new();
        let mut margin = Vec::with_capacity(leaves.1 - leaves.0);
        // Most groups of leaves are deep inside the tile, which one query on
        // their parent settles. Groups next to each other share the start of
        // their searches.
        let (mut block, mut near) = (usize::MAX, Vec::new());
        for group in leaves.0 / FAN..leaves.1.div_ceil(FAN) {
            let span = (group * FAN).max(leaves.0)..((group + 1) * FAN).min(leaves.1);
            let nodes = &ix.levels[0][span];
            let widest = nodes.iter().fold(0.0f64, |m, a| m.max(MARGIN * a.r));
            let parent = ix.levels.get(1).map(|l| l[group]);
            if block != group / FAN {
                block = group / FAN;
                let nodes = ix.levels[0].chunks(FAN * FAN).nth(block).unwrap_or(&[]);
                let widest = nodes.iter().fold(0.0f64, |m, a| m.max(MARGIN * a.r));
                ix.near_block(block, widest, leaves, &mut st, &mut near);
            }
            found.clear();
            let settled = parent.is_some_and(|p| {
                st.clone_from(&near);
                ix.near(p, widest, leaves, MAX_GROUP_LOADS, &mut st, &mut found)
            });
            for &a in nodes {
                let m = MARGIN * a.r;
                if !settled {
                    found.clear();
                    st.clone_from(&near);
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
                        return Err(Error::Coincident);
                    }
                }
            }
        }
        let mine = |v: u32| (v as usize) < own;
        let mut todo: Vec<u32> = Vec::new();
        let mut next = 0u32;
        // Sites on great circles with an empty side, all of them in the hull.
        let mut rims: Vec<HashSet<u32>> = Vec::new();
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
            // All facets between the sites of a rim have the same empty cap, a
            // hemisphere. Checking each against every site takes far too long.
            if tri.d.abs() <= tri.err {
                let ids = tri.v.map(|v| h.gid[v as usize]);
                if rims.iter().any(|r| ids.iter().all(|g| r.contains(g))) {
                    continue;
                }
                if let Some(rim) = ix.rim(h, tri) {
                    let loaded: HashSet<u32> = h.gid.iter().copied().collect();
                    for &g in rim.iter().filter(|g| !loaded.contains(g)) {
                        let i = push(h, g as usize);
                        if !h.insert(i, None) {
                            return Err(Error::Coincident);
                        }
                        todo.extend_from_slice(&h.fresh);
                    }
                    rims.push(rim.into_iter().collect());
                    todo.push(t);
                    continue;
                }
            }
            if let Some(g) = ix.violator(h, tri, leaves, &mut st) {
                let i = push(h, g as usize);
                if !h.insert(i, Some(t)) {
                    return Err(Error::Coincident);
                }
                todo.extend_from_slice(&h.fresh);
            }
        }
    }

    // The tile holding a facet's smallest global id owns it.
    let mine = |v: u32| (v as usize) < own;
    let mut summary = Summary::default();
    tile.vertices.clear();
    tile.corners.clear();
    tile.loops.clear();
    tile.lens.clear();
    tile.foreign.clear();
    tile.vertices.reserve(2 * own + 1024);
    tile.loops.reserve(6 * own + 1024);
    tile.lens.reserve(own);
    start.clear();
    start.resize(own, u32::MAX);
    // The planes are not needed any more. The loops visit facets in no order
    // that suits the cache, so put all they read in the facet itself.
    for (i, t) in h.tri.iter_mut().enumerate() {
        for e in 0..3 {
            if mine(t.v[e]) {
                start[t.v[e] as usize] = (4 * i + e) as u32;
            }
        }
        t.finish();
    }
    // Rounding can put a site strictly inside the hull of others within about
    // 1e-8 of it.
    if start.contains(&u32::MAX) {
        return Err(Error::Coincident);
    }
    // Number facets as the loops first reach them, so that neighbours end up
    // close together in the output.
    let Hull { tri, gid, .. } = h;
    let input = |v: u32| ix.site[gid[v as usize] as usize] as u32;
    for (j, &h0) in start.iter().enumerate() {
        // The processor cannot guess which facets come next. Fetch one of a
        // later site's facets, and once that is here, its neighbours.
        if let Some(&e) = start.get(j + FAR) {
            prefetch(tri, (e >> 2) as usize);
        }
        if let Some(&e) = start.get(j + NEAR) {
            for a in tri[(e >> 2) as usize].a {
                prefetch(tri, (a >> 2) as usize);
            }
        }
        let first = tile.loops.len();
        let mut e = h0;
        // The loop's last facet comes before its first.
        let mut last = tri[(h0 >> 2) as usize].a[(h0 & 3) as usize] >> 2;
        let mut last_x = tri[last as usize].vertex();
        loop {
            let i = e >> 2;
            let t = &mut tri[i as usize];
            let x = t.vertex();
            if (0..3).all(|k| (x[k] - last_x[k]).abs() < limit) {
                let ends = [t.v, tri[last as usize].v];
                summary
                    .short
                    .extend(ends.as_flattened().iter().map(|&v| input(v)));
            }
            (last, last_x) = (i, x);
            let t = &mut tri[i as usize];
            if t.slot() == Tri::NO_SLOT {
                let mut slot = tile.vertices.len() as u32;
                let mut owned = true;
                if !t.v.iter().all(|&v| mine(v)) {
                    let (id, min) = key(gid, t);
                    owned = min as usize >= base;
                    if owned {
                        summary.shared.insert(id, slot);
                    } else {
                        slot = FOREIGN | tile.foreign.len() as u32;
                        tile.foreign.push((id, min));
                    }
                }
                if owned {
                    tile.vertices.push(x);
                    if want_corners {
                        tile.corners.push(t.v.map(input));
                    }
                }
                t.set_slot(slot);
            }
            tile.loops.push(t.slot());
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
    fn finish(&self, b: usize, tile: Tile, summary: Summary) -> Result<(), Error> {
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
                    return Err(Error::Internal("tiles produced too many facets"));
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

    fn write(&self, b: usize, first: (usize, usize), t: &Tile) -> Result<(), Error> {
        let foreign = t
            .foreign
            .iter()
            .map(|&(id, min)| {
                let o = self.starts.partition_point(|&s| s <= min as usize) - 1;
                let owner = self.done[o].get();
                let slot = owner.and_then(|(first, s)| Some(*first as u32 + *s.shared.get(&id)?));
                slot.ok_or(Error::Internal("tiles disagree on a facet"))
            })
            .collect::<Result<Vec<u32>, Error>>()?;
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

/// Storage kept between diagrams, so that repeated calls touch less new memory.
#[derive(Default)]
pub(crate) struct Workspace {
    index: Index,
    scratch: Vec<Scratch>,
    tiles: Vec<Tile>,
}

impl Workspace {
    /// For a single diagram.
    pub(crate) fn one_shot() -> Self {
        // glibc maps and unmaps each large block separately until it has seen
        // one freed. Showing it one, never touched, spares every worker that.
        drop(std::hint::black_box(Vec::<u8>::with_capacity(16 << 20)));
        Self::default()
    }
}

/// Compute the spherical Voronoi diagram of unit vectors, which must be
/// distinct once merged.
pub(crate) fn compute(
    space: &mut Workspace,
    points: &[[f32; 3]],
    options: Options<'_>,
) -> Result<Diagram, Error> {
    let mut diagram = Diagram::default();
    let Diagram {
        vertices,
        cells,
        indices,
        corners,
        short,
    } = &mut diagram;
    if points.len() < 4 {
        return Err(Error::TooFew);
    }
    space.index.rebuild(points, cells)?;
    if let Some(merge) = options.merge {
        let pairs = space
            .index
            .close_pairs(points, merge.threshold, merge.max_pairs)
            .ok_or(Error::TooManyPairs)?;
        if !pairs.is_empty() {
            space.index.remove(&(merge.resolve)(&pairs));
        }
    }
    let n = space.index.pos.len();
    if n < 4 {
        return Err(Error::TooFew);
    }
    cells.truncate(n);
    space.index.spread_anchors()?;
    let limit = (options.short * 1.01 + SHORT).max(SHORT);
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
        corners: options.corners.then(|| {
            corners.reserve_exact(nv);
            Out(corners.as_mut_ptr())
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
                    return Ok::<(), Error>(());
                }
                let mut tile = out.queue.lock().unwrap().spare.pop().unwrap_or_default();
                let summary = build_tile(
                    ix,
                    &starts,
                    b,
                    options.corners,
                    limit,
                    &mut scratch,
                    &mut tile,
                )?;
                out.finish(b, tile, summary)?;
            }
        })?;

    let queue = out.queue.into_inner().unwrap();
    let total = queue.total;
    if total != (nv, ni) {
        return Err(Error::Internal("facet count violates Euler's formula"));
    }
    let done = out.done.iter().filter_map(OnceLock::get);
    short.extend(done.flat_map(|(_, s)| &s.short));
    short.sort_unstable();
    short.dedup();
    // SAFETY: all tiles succeeded and filled exactly these counts.
    unsafe {
        vertices.set_len(nv);
        indices.set_len(ni);
        if options.corners {
            corners.set_len(nv);
        }
    }
    space.tiles = queue.spare;
    space.scratch = idle.into_inner().unwrap();
    Ok(diagram)
}
