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
    /// Input index by global id, and positions by global id.
    site: Vec<u32>,
    pos: Vec<P2>,
    levels: Vec<Vec<Node>>,
}

impl Index {
    fn new(points: &[P2]) -> Result<Self, String> {
        let n = points.len();
        const BUCKETS: usize = 1 << 12;
        const SHIFT: u32 = 32 + 20;
        let chunk = n.div_ceil(64);
        let (lo, hi) = points
            .par_iter()
            .fold(
                || ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
                |(lo, hi), p| {
                    // `max` drops NaN, so fold it into an infinity instead.
                    let p = p.map(|x| if x.is_nan() { f64::INFINITY } else { x });
                    (
                        [lo[0].min(p[0]), lo[1].min(p[1])],
                        [hi[0].max(p[0]), hi[1].max(p[1])],
                    )
                },
            )
            .reduce(
                || ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
                |(a, b), (c, d)| {
                    (
                        [a[0].min(c[0]), a[1].min(c[1])],
                        [b[0].max(d[0]), b[1].max(d[1])],
                    )
                },
            );
        if [lo[0], lo[1], hi[0], hi[1]].iter().any(|x| x.abs() >= 1e30) {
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
        let pos: Vec<P2> = site.par_iter().map(|&i| points[i as usize]).collect();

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
struct Tile {
    triangles: Vec<[u32; 3]>,
    /// Half-edge code per owned half-edge, `NONE`, or `PENDING`.
    adjacent: Vec<u32>,
    /// Links this tile knows for triangles owned elsewhere.
    remote: Vec<(u32, u32)>,
    /// Triangles owned by other tiles, by key and smallest global id.
    foreign: Vec<(FacetKey, u32)>,
    /// Slots of owned triangles that other tiles also touch.
    shared: KeyMap,
    hull_edges: usize,
    inserted: usize,
    searched: usize,
}

#[derive(Default)]
struct Scratch {
    mesh: Mesh,
    /// Half-edge code of edge 0 of each local triangle, and which local corner
    /// has its smallest global id. Output triangles start there.
    code: Vec<(u32, u8)>,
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
) -> Result<Tile, String> {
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
            // Every site in the circle is within its diameter of any corner, so
            // a loaded margin that wide certifies the triangle.
            if tri.circle().is_some_and(|(_, r)| m >= 4.01 * r * r) {
                continue;
            }
            searched += 1;
            if let Some(g) = ix.violator(h, &tri, leaves, &mut st) {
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
    let mut tile = Tile {
        triangles: Vec::with_capacity(2 * own + 1024),
        adjacent: Vec::new(),
        remote: Vec::new(),
        foreign: Vec::new(),
        shared: KeyMap::default(),
        hull_edges: 0,
        inserted: h.p.len(),
        searched,
    };
    code.clear();
    code.resize(h.tri.len(), (PENDING, 0));
    for (i, t) in h.tri.iter().enumerate() {
        let k = t.v.iter().filter(|&&v| mine(v)).count();
        if k == 0 {
            continue;
        }
        let g = t.v.map(|v| gid(h, v));
        let first = (0..3).min_by_key(|&e| g[e]).unwrap();
        let owned = g[first] as usize >= base;
        if t.is_ghost() {
            code[i] = (NONE, 0);
            tile.hull_edges += owned as usize;
            continue;
        }
        let g = [g[first], g[(first + 1) % 3], g[(first + 2) % 3]];
        let id = ((g[0] as u64) << 32 | g[1] as u64, g[2] as u64);
        if !owned {
            code[i] = (FOREIGN | (3 * tile.foreign.len()) as u32, first as u8);
            tile.foreign.push((id, g[0]));
            continue;
        }
        let slot = tile.triangles.len() as u32;
        if k < 3 {
            tile.shared.insert(id, slot);
        }
        code[i] = (3 * slot, first as u8);
        tile.triangles.push(g.map(|g| ix.site[g as usize]));
    }
    // The tile holding an edge's smaller global id links its two half-edges:
    // it has certified both triangles, which the owner of either might not.
    let half_edge = |h: u32| {
        let (c, first) = code[(h >> 2) as usize];
        match c {
            NONE => NONE,
            c => c + ((h & 3) + 3 - first as u32) % 3,
        }
    };
    tile.adjacent.resize(3 * tile.triangles.len(), PENDING);
    for (i, t) in h.tri.iter().enumerate() {
        if code[i].0 >= PENDING {
            continue;
        }
        for e in 0..3 {
            let (x, y) = (t.v[e], t.v[(e + 1) % 3]);
            if !mine(x) && !mine(y) || (gid(h, x).min(gid(h, y)) as usize) < base {
                continue;
            }
            let (me, other) = (half_edge((4 * i + e) as u32), half_edge(t.a[e]));
            if me & FOREIGN != 0 {
                tile.remote.push((me, other));
            } else {
                tile.adjacent[me as usize] = other;
            }
        }
    }
    Ok(tile)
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
    let tiles = (0..count)
        .into_par_iter()
        .map_init(Scratch::default, |scratch, b| {
            build_tile(&ix, &starts, b, scratch)
        })
        .collect::<Result<Vec<Tile>, String>>()?;

    let mut first = vec![0usize];
    for t in &tiles {
        first.push(first.last().unwrap() + t.triangles.len());
    }
    let total = *first.last().unwrap();
    let hull: usize = tiles.iter().map(|t| t.hull_edges).sum();
    if total + hull != 2 * n - 2 {
        return Err(format!(
            "Euler mismatch: {total} triangles, {hull} hull edges"
        ));
    }
    let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(total);
    let mut adjacent: Vec<[u32; 3]> = Vec::with_capacity(total);
    let tp = Out(triangles.as_mut_ptr());
    let ap = Out(adjacent.as_mut_ptr().cast::<u32>());
    let linked = tiles
        .par_iter()
        .enumerate()
        .map(|(b, t)| {
            let (tp, ap) = (&tp, &ap);
            // SAFETY (all writes): triangle ranges are disjoint by prefix sum,
            // and each half-edge is linked by exactly one tile: its owner, or
            // the one tile that lists it as remote while the owner skips it.
            for (j, &v) in t.triangles.iter().enumerate() {
                unsafe { tp.put(first[b] + j, v) };
            }
            let foreign = t
                .foreign
                .iter()
                .map(|&(id, min)| {
                    let o = starts.partition_point(|&s| s <= min as usize) - 1;
                    let slot = tiles[o].shared.get(&id);
                    Ok(first[o] + *slot.ok_or("tiles disagree on a triangle")? as usize)
                })
                .collect::<Result<Vec<usize>, &str>>()?;
            let global = |c: u32| match c {
                NONE => NONE as usize,
                c if c & FOREIGN != 0 => {
                    let c = (c & !FOREIGN) as usize;
                    3 * foreign[c / 3] + c % 3
                }
                c => 3 * first[b] + c as usize,
            };
            let mut linked = t.remote.len();
            for &(at, to) in &t.remote {
                unsafe { ap.put(global(at), global(to) as u32) };
            }
            for (j, &c) in t.adjacent.iter().enumerate() {
                if c != PENDING {
                    unsafe { ap.put(3 * first[b] + j, global(c) as u32) };
                    linked += 1;
                }
            }
            Ok::<usize, String>(linked)
        })
        .try_reduce(|| 0, |a, b| Ok(a + b))?;
    if linked != 3 * total {
        return Err("tiles left half-edges unlinked".into());
    }
    // SAFETY: all tiles succeeded and every element was written.
    unsafe {
        triangles.set_len(total);
        adjacent.set_len(total);
    }
    Ok(Triangulation {
        triangles,
        adjacent,
        inserted: tiles.iter().map(|t| t.inserted).sum(),
        searched: tiles.iter().map(|t| t.searched).sum(),
    })
}
