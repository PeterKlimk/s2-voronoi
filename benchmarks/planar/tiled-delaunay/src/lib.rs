//! Tiled parallel Delaunay triangulation of the plane: the planar port of
//! `benchmarks/competitors/tiled-hull`.
//!
//! 1. Hilbert-sort sites; group runs of 16 into leaves of an implicit BVH.
//! 2. Cut the order into tiles. Each tile independently triangulates its own
//!    sites, a few global extreme points, and nearby foreign leaves.
//! 3. Every triangle touching an own site, ghosts included, is certified
//!    against all sites, by the loaded margin or a BVH search. A violator is
//!    inserted and its new triangles are certified in turn.
//! 4. Exact predicates with id-based tie-breaking make tiles agree, so shared
//!    triangles match by key with no repair stage.
pub mod geom;
mod mesh;
pub mod verify;

use geom::*;
use mesh::Mesh;
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

const LEAF: usize = 16;
const FAN: usize = 8;
const TILE_SITES: usize = 20_000;
/// Mid-sized inputs use up to 16 smaller tiles so that they still spread out.
const MIN_TILE_SITES: usize = 5_000;
const MAX_TILES: usize = 256;
/// Loaded margin around a leaf, in leaf radii.
const MARGIN: f64 = 1.0;
/// A leaf needing more foreign leaves than this is left to the BVH search.
const MAX_LEAF_LOADS: usize = 48;
/// Likewise for a group of leaves, whose leaves are then queried one by one.
const MAX_GROUP_LOADS: usize = 96;

/// Marks a half-edge on the convex hull in `Triangulation::adjacent`.
pub const NONE: u32 = u32::MAX;
/// Half-edge that another tile is responsible for linking.
const PENDING: u32 = u32::MAX - 1;

pub struct Triangulation {
    /// Counterclockwise input indices.
    pub triangles: Vec<[u32; 3]>,
    /// Opposite half-edge `3 * triangle + edge` for edge `v[e] -> v[e + 1]`.
    pub adjacent: Vec<[u32; 3]>,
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
    c: P2,
    r: f64,
}

fn dist(a: P2, b: P2) -> f64 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

struct Index {
    /// Extreme sites in 16 directions; they pin every tile near the hull.
    anchors: Vec<u32>,
    /// By global id: input index in the low half, and position.
    site: Vec<u64>,
    pos: Vec<P2>,
    levels: Vec<Vec<Node>>,
}

impl Index {
    fn new(points: &[P2]) -> Result<Self, String> {
        let n = points.len();
        const BUCKETS: usize = 1 << 12;
        const SHIFT: u32 = 32 + 20;
        // Each chunk has its own histogram, so it must be worth one.
        let chunk = n.div_ceil(64).max(4 * BUCKETS);
        type Bounds = (P2, P2, bool);
        let empty: Bounds = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2], true);
        let (lo, hi, valid) = points
            .par_chunks(chunk)
            .map(|c| {
                c.iter().fold(empty, |(lo, hi, ok), p| {
                    (
                        [lo[0].min(p[0]), lo[1].min(p[1])],
                        [hi[0].max(p[0]), hi[1].max(p[1])],
                        ok & (p[0].abs() < 1e30) & (p[1].abs() < 1e30),
                    )
                })
            })
            .reduce(
                || empty,
                |(a, b, x), (c, d, y)| {
                    (
                        [a[0].min(c[0]), a[1].min(c[1])],
                        [b[0].max(d[0]), b[1].max(d[1])],
                        x & y,
                    )
                },
            );
        if !valid {
            return Err("coordinates must be finite and below 1e30".into());
        }
        let scale = 65536.0 / (hi[0] - lo[0]).max(hi[1] - lo[1]).max(f64::MIN_POSITIVE);
        let cell = |x: f64, lo: f64| (((x - lo) * scale) as u32).min(65535);
        let keys: Vec<u64> = points
            .par_iter()
            .enumerate()
            .map(|(i, p)| {
                let key = hilbert(cell(p[0], lo[0]), cell(p[1], lo[1]));
                ((key as u64) << 32) | i as u64
            })
            .collect();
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
        let mut site: Vec<u64> = Vec::with_capacity(n);
        let mut pos: Vec<P2> = Vec::with_capacity(n);
        let (sp, pp) = (Out(site.as_mut_ptr()), Out(pos.as_mut_ptr()));
        keys.par_chunks(chunk).zip(starts).for_each(|(c, mut h)| {
            let sp = &sp;
            for &k in c {
                let b = (k >> SHIFT) as usize;
                // SAFETY: histogram offsets partition 0..n.
                unsafe { sp.put(h[b], k) };
                h[b] += 1;
            }
        });
        // SAFETY: every slot was written exactly once above.
        unsafe { site.set_len(n) };
        let mut buckets = Vec::new();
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
                unsafe { pp.put(first + j, points[k as u32 as usize]) };
            }
        });
        // SAFETY: as above.
        unsafe { pos.set_len(n) };

        // Covers rounding of coordinates that are large next to their spread.
        let slack = 1e-15 * (lo[0].abs() + lo[1].abs() + hi[0].abs() + hi[1].abs());
        let mut levels = vec![pos
            .par_chunks(LEAF)
            .map(|c| {
                let m = c.iter().fold([0.0; 2], |a, p| [a[0] + p[0], a[1] + p[1]]);
                let m = m.map(|x| x / c.len() as f64);
                let r = c.iter().fold(0.0f64, |r, &p| r.max(dist(p, m)));
                Node {
                    c: m,
                    r: r * (1.0 + 1e-12) + slack,
                }
            })
            .collect::<Vec<Node>>()];
        while levels.last().unwrap().len() > FAN {
            let up = levels
                .last()
                .unwrap()
                .par_chunks(FAN)
                .map(|c| {
                    let m = c
                        .iter()
                        .fold([0.0; 2], |a, p| [a[0] + p.c[0], a[1] + p.c[1]]);
                    let m = m.map(|x| x / c.len() as f64);
                    let r = c.iter().fold(0.0f64, |r, p| r.max(dist(p.c, m) + p.r));
                    Node {
                        c: m,
                        r: r * (1.0 + 1e-12) + slack,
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
        for k in 0..16 {
            let t = k as f64 * std::f64::consts::PI / 8.0;
            ix.anchors.push(ix.extreme([t.cos(), t.sin()]));
        }
        ix.anchors.sort_unstable();
        ix.anchors.dedup();
        Ok(ix)
    }

    /// Global id of the site farthest in direction `d`.
    fn extreme(&self, d: P2) -> u32 {
        let len = dot(d, d).sqrt();
        let (mut best, mut value) = (0, f64::NEG_INFINITY);
        let mut st = Vec::new();
        self.roots(&mut st);
        while let Some((l, i)) = st.pop() {
            let b = self.levels[l as usize][i as usize];
            if dot(d, b.c) + 1.000_001 * len * b.r < value {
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

    /// The site deepest in conflict with `t`, if there is one. Sites in `own`
    /// leaves are already in the mesh and cannot conflict.
    fn violator(
        &self,
        mesh: &Mesh,
        t: &Tri,
        own: (usize, usize),
        st: &mut Vec<(u32, u32)>,
    ) -> Option<u32> {
        let ids = t.v.map(|v| gid(mesh, v));
        let o = mesh.p[t.v[0] as usize];
        let circle = t.circle().map(|(c, r)| ([o[0] + c[0], o[1] + c[1]], r));
        let mut best = None;
        let mut value = f64::NEG_INFINITY;
        self.roots(st);
        while let Some((l, i)) = st.pop() {
            let span = FAN.pow(l);
            let first = i as usize * span;
            if first >= own.0 && first + span <= own.1 {
                continue;
            }
            let b = self.levels[l as usize][i as usize];
            let mut ub = t.tangent_bound(sub(b.c, o), b.r);
            if ub < 0.0 {
                continue;
            }
            if let Some((c, r)) = circle {
                let near = dist(c, b.c) * (1.0 - 1e-15) - b.r;
                if near > r {
                    continue;
                }
                // Not conservative, but only used to rank known violators.
                let near = near.max(0.0);
                ub = ub.min(t.n[2].abs() * (r - near) * (r + near));
            }
            if best.is_some() && ub <= value {
                continue;
            }
            if l > 0 {
                self.children(l, i, st);
                continue;
            }
            let lo = i as usize * LEAF;
            for g in lo..(lo + LEAF).min(self.pos.len()) {
                let q = self.pos[g];
                let (s, err) = t.value(&mesh.p, q);
                let g = g as u32;
                if s >= -err && s > value && !ids.contains(&g) && t.sees(&mesh.p, &mesh.gid, q, g) {
                    (best, value) = (Some(g), s);
                }
            }
        }
        best
    }
}

/// High bit of a half-edge code: `3 * foreign index + edge`, not a slot.
const FOREIGN: u32 = 1 << 31;

/// Compact result of one tile. The mesh itself stays in per-worker scratch, so
/// its much larger storage is recycled in cache instead of being retained.
#[derive(Default)]
struct Tile {
    triangles: Vec<[u32; 3]>,
    /// Half-edge code per owned half-edge, `NONE`, or `PENDING`.
    adjacent: Vec<u32>,
    /// Links this tile knows for triangles owned elsewhere.
    remote: Vec<(u32, u32)>,
    /// Triangles owned by other tiles, by key and smallest global id.
    foreign: Vec<(FacetKey, u32)>,
}

/// What must outlive a tile's buffers.
#[derive(Default)]
struct Summary {
    /// Slots of owned triangles that other tiles also touch.
    shared: KeyMap,
    hull_edges: usize,
    inserted: usize,
    searched: usize,
}

#[derive(Default)]
struct Scratch {
    mesh: Mesh,
    /// `4 * index + first` by local triangle, where `first` is the local corner
    /// that output corner 0 maps to, or `NONE`; the index is a slot, or refers
    /// to `foreign` if the high bit is set.
    code: Vec<u32>,
}

fn gid(m: &Mesh, v: u32) -> u32 {
    if v == INF {
        INF
    } else {
        m.gid[v as usize]
    }
}

fn build_tile(
    ix: &Index,
    starts: &[usize],
    b: usize,
    scratch: &mut Scratch,
    tile: &mut Tile,
) -> Result<Summary, String> {
    let (base, end) = (starts[b], starts[b + 1]);
    let own = end - base;
    let Scratch { mesh, code } = scratch;
    let h = mesh;
    h.clear();
    h.p.reserve(own + own / 3 + 2048);
    h.gid.reserve(own + own / 3 + 2048);
    h.tri.reserve(2 * own + own / 2 + 4096);

    // Own sites are locals 0..own; anchors and halo sites follow.
    h.p.extend_from_slice(&ix.pos[base..end]);
    h.gid.extend(base as u32..end as u32);
    let push = |h: &mut Mesh, g: usize| {
        h.p.push(ix.pos[g]);
        h.gid.push(g as u32);
        h.p.len() - 1
    };
    let coincident = || String::from("coincident sites");

    // Extreme points first, so later ghosts are near the true hull.
    let mut anchors: Vec<usize> = ix
        .anchors
        .iter()
        .map(|&g| match g as usize {
            g if (base..end).contains(&g) => g - base,
            g => push(h, g),
        })
        .collect();
    let a = h.p[anchors[0]];
    let far = |i: usize| dist(a, h.p[i]);
    let k = (1..anchors.len()).max_by(|&x, &y| far(anchors[x]).total_cmp(&far(anchors[y])));
    anchors.swap(1, k.ok_or("sites are collinear")?);
    let b = h.p[anchors[1]];
    let off = |i: usize| orient(a, b, h.p[i]).abs();
    let k = (2..anchors.len()).max_by(|&x, &y| off(anchors[x]).total_cmp(&off(anchors[y])));
    anchors.swap(2, k.ok_or("sites are collinear")?);
    if !h.seed([anchors[0], anchors[1], anchors[2]]) {
        return Err("sites are collinear".into());
    }
    for &i in &anchors[3..] {
        if !h.insert(i, None) {
            return Err(coincident());
        }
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
            // Every site in the circle is within its diameter of any corner, so
            // a loaded margin that wide certifies the triangle.
            if tri.diameter_within(m) {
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

    // The tile holding a triangle's smallest global id owns it.
    let mine = |v: u32| (v as usize) < own;
    let mut summary = Summary {
        inserted: h.p.len(),
        searched,
        ..Summary::default()
    };
    let site = &ix.site[base..end];
    tile.triangles.clear();
    tile.remote.clear();
    tile.foreign.clear();
    tile.triangles.reserve(2 * own + 1024);
    code.clear();
    code.reserve(h.tri.len());
    for t in &h.tri {
        let slot = tile.triangles.len() as u32;
        let k = t.v.iter().filter(|&&v| mine(v)).count();
        if k == 3 {
            tile.triangles.push(t.v.map(|v| site[v as usize] as u32));
            code.push(4 * slot);
            continue;
        }
        if k == 0 {
            code.push(NONE);
            continue;
        }
        // Other tiles name these half-edges too, so start at the smallest id.
        let g = t.v.map(|v| gid(h, v));
        let first = (0..3).min_by_key(|&e| g[e]).unwrap();
        let owned = g[first] as usize >= base;
        if t.is_ghost() {
            summary.hull_edges += owned as usize;
            code.push(NONE);
            continue;
        }
        let g = [g[first], g[(first + 1) % 3], g[(first + 2) % 3]];
        let id = ((g[0] as u64) << 32 | g[1] as u64, g[2] as u64);
        if owned {
            summary.shared.insert(id, slot);
            tile.triangles.push(g.map(|g| ix.site[g as usize] as u32));
            code.push(4 * slot + first as u32);
        } else {
            code.push(FOREIGN | (4 * tile.foreign.len() + first) as u32);
            tile.foreign.push((id, g[0]));
        }
    }
    let half_edge = |h: u32| match code[(h >> 2) as usize] {
        NONE => NONE,
        c => {
            let turn = (h & 3) + 3 - (c & 3);
            let edge = if turn >= 3 { turn - 3 } else { turn };
            (c & FOREIGN) | (((c & !FOREIGN) >> 2) * 3 + edge)
        }
    };
    tile.adjacent.clear();
    tile.adjacent.resize(3 * tile.triangles.len(), PENDING);
    for (t, &c) in h.tri.iter().zip(&*code) {
        if c == NONE {
            continue;
        }
        if t.v.iter().all(|&v| mine(v)) {
            let at = 3 * (c >> 2) as usize;
            for (out, &h) in tile.adjacent[at..at + 3].iter_mut().zip(&t.a) {
                *out = half_edge(h);
            }
            continue;
        }
        // The tile holding an edge's smaller global id links its two sides: it
        // has certified both triangles, which the owner of either might not.
        for e in 0..3 {
            let (x, y) = (t.v[e], t.v[(e + 1) % 3]);
            if !mine(x) && !mine(y) || (gid(h, x).min(gid(h, y)) as usize) < base {
                continue;
            }
            let edge = (e as u32 + 3 - (c & 3)) % 3;
            let me = (c & FOREIGN) | (((c & !FOREIGN) >> 2) * 3 + edge);
            let other = half_edge(t.a[e]);
            if me & FOREIGN != 0 {
                tile.remote.push((me, other));
            } else {
                tile.adjacent[me as usize] = other;
            }
        }
    }
    Ok(summary)
}

/// Output shared by all tiles. A tile can be written once the sizes of all
/// earlier ones are known; triangles it shares are owned by earlier tiles.
struct Output<'a> {
    starts: &'a [usize],
    triangles: Out<[u32; 3]>,
    adjacent: Out<u32>,
    capacity: usize,
    /// Per tile: first output triangle, and summary.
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
    total: usize,
    linked: usize,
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
                q.total += tile.triangles.len();
                q.next += 1;
                if q.total > self.capacity {
                    return Err("tiles produced too many triangles".into());
                }
                let _ = self.done[b].set((first, summary));
                ready.push((first, tile));
            }
        }
        for (first, tile) in ready {
            let linked = self.write(first, &tile)?;
            let mut q = self.queue.lock().unwrap();
            q.linked += linked;
            q.spare.push(tile);
        }
        Ok(())
    }

    /// Returns the number of half-edges linked.
    fn write(&self, first: usize, t: &Tile) -> Result<usize, String> {
        let foreign = t
            .foreign
            .iter()
            .map(|&(id, min)| {
                let o = self.starts.partition_point(|&s| s <= min as usize) - 1;
                let owner = self.done[o].get();
                let slot = owner.and_then(|(first, s)| Some(first + *s.shared.get(&id)? as usize));
                slot.ok_or("tiles disagree on a triangle")
            })
            .collect::<Result<Vec<usize>, &str>>()?;
        let global = |c: u32| match c {
            NONE => NONE,
            c if c & FOREIGN != 0 => {
                let c = c & !FOREIGN;
                3 * foreign[c as usize / 3] as u32 + c % 3
            }
            c => 3 * first as u32 + c,
        };
        // SAFETY (all writes): triangle ranges are disjoint and within capacity
        // by the running total, and each half-edge is linked by exactly one
        // tile: its owner, or the one that lists it as remote while the owner
        // skips it.
        for (j, &v) in t.triangles.iter().enumerate() {
            unsafe { self.triangles.put(first + j, v) };
        }
        for &(at, to) in &t.remote {
            unsafe { self.adjacent.put(global(at) as usize, global(to)) };
        }
        let mut linked = t.remote.len();
        for (j, &c) in t.adjacent.iter().enumerate() {
            if c != PENDING {
                unsafe { self.adjacent.put(3 * first + j, global(c)) };
                linked += 1;
            }
        }
        Ok(linked)
    }
}

/// Delaunay triangulation of distinct points that are not all collinear.
pub fn triangulate(points: &[P2]) -> Result<Triangulation, String> {
    let n = points.len();
    if n < 3 || n >= INF as usize {
        return Err("unsupported number of sites".into());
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
    let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(2 * n);
    let mut adjacent: Vec<[u32; 3]> = Vec::with_capacity(2 * n);
    let out = Output {
        starts: &starts,
        triangles: Out(triangles.as_mut_ptr()),
        adjacent: Out(adjacent.as_mut_ptr().cast::<u32>()),
        capacity: 2 * n,
        done: (0..count).map(|_| OnceLock::new()).collect(),
        queue: Mutex::default(),
    };
    // Workers take tiles in order, so few finished ones wait for their place.
    let next = AtomicUsize::new(0);
    (0..rayon::current_num_threads())
        .into_par_iter()
        .with_max_len(1)
        .try_for_each(|_| {
            let mut scratch = Scratch::default();
            loop {
                let b = next.fetch_add(1, Relaxed);
                if b >= count {
                    return Ok::<(), String>(());
                }
                let mut tile = out.queue.lock().unwrap().spare.pop().unwrap_or_default();
                let summary = build_tile(&ix, &starts, b, &mut scratch, &mut tile)?;
                out.finish(b, tile, summary)?;
            }
        })?;

    let Queue { total, linked, .. } = *out.queue.lock().unwrap();
    let done = || out.done.iter().filter_map(OnceLock::get).map(|(_, s)| s);
    let hull: usize = done().map(|s| s.hull_edges).sum();
    if total + hull != 2 * n - 2 {
        return Err(format!(
            "Euler mismatch: {total} triangles, {hull} hull edges"
        ));
    }
    if linked != 3 * total {
        return Err("tiles left half-edges unlinked".into());
    }
    let inserted = done().map(|s| s.inserted).sum();
    let searched = done().map(|s| s.searched).sum();
    // SAFETY: all tiles succeeded and every element was written.
    unsafe {
        triangles.set_len(total);
        adjacent.set_len(total);
    }
    Ok(Triangulation {
        triangles,
        adjacent,
        inserted,
        searched,
    })
}
