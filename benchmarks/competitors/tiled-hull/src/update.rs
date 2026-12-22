//! Diagrams of moving sites, repaired from one step to the next.
//!
//! The previous triangulation is kept and tested against the new positions:
//!
//! 1. every facet still faces outward, and one direction lies in exactly one of
//!    them, so the facets still cover the sphere exactly once;
//! 2. no facet sees the site across any of its edges, exactly.
//!
//! Together these prove the triangulation Delaunay, as they would for one built
//! from scratch. Edges failing (2) are flipped; anything else means a rebuild.
use crate::{geom::*, run, Diagram, Out, Workspace};
use rayon::prelude::*;

/// Facets per parallel piece. Fixed, so that results do not depend on threads.
const PIECE: usize = 1 << 15;
/// Sites per piece of cell loops, with about as many facets.
const SITES: usize = PIECE / 2;
/// With more bad edges than one per this many sites, a rebuild is cheaper.
const MAX_BAD: usize = 4;
/// Up to one changed loop per this many sites, loops are patched one by one.
const MAX_PATCH: usize = 8;
/// Any direction will do that is on no edge; a tie causes a rebuild.
const PROBE: D3 = [0.350_517_283, -0.612_908_117, 0.708_153_939];

/// How [`Moving::update`] obtained its diagram.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Rebuilt,
    Repaired { flips: usize },
}

/// The diagram of a set of sites that moves a little at a time.
///
/// Repairs may leave unused entries between the diagram's loops in `indices`.
#[derive(Default)]
pub struct Moving {
    space: Workspace,
    diagram: Diagram,
    /// Topology, by vertex of `diagram`: the corners of its facet as internal
    /// site ids, and links as in `Tri`, made when first needed.
    corners: Vec<[u32; 3]>,
    links: Vec<[u32; 3]>,
    /// By internal site id: one of its corners, and its number of corners.
    first: Vec<u32>,
    degree: Vec<u32>,
    ids: Vec<u32>,
    valid: bool,
}

/// A bad edge met a facet that the sites' motion turned over.
struct Broken;

fn facet(p: &[D3], v: [u32; 3]) -> Tri {
    let [x, y, z] = v.map(|i| p[i as usize]);
    let mut t = Tri::EMPTY;
    t.set(v, [0; 3], x, &Spoke::new(x, y), &Spoke::new(x, z));
    t
}

fn vertex(t: &Tri) -> [f32; 3] {
    let s = 1.0 / dot(t.n, t.n).sqrt();
    t.n.map(|x| (x * s) as f32)
}

/// Whether `t` contains `PROBE`; `None` if it is on the boundary.
fn contains_probe(p: &[D3], t: &Tri) -> Option<bool> {
    // An outward facet lies inside its own cap, which nearly all miss. The slack
    // far exceeds rounding and the error in PROBE's length.
    let slack = 1e-6 * (t.n[0].abs() + t.n[1].abs() + t.n[2].abs()) + t.err;
    if dot(t.n, PROBE) - t.d < -slack {
        return Some(false);
    }
    let mut inside = true;
    for e in 0..3 {
        let (x, y) = (p[t.v[e] as usize], p[t.v[(e + 1) % 3] as usize]);
        // Positive when PROBE is left of the arc from x to y.
        let s = side([0.0; 3], x, y, PROBE);
        if s == 0.0 {
            return None;
        }
        inside &= s > 0.0;
    }
    Some(inside)
}

/// Mutable view of a run of facets, starting at facet `base`.
struct Piece<'a> {
    base: usize,
    corners: &'a mut [[u32; 3]],
    links: &'a mut [[u32; 3]],
    vertices: &'a mut [[f32; 3]],
    p: &'a [D3],
    ids: &'a [u32],
}

#[derive(Default)]
struct Flips {
    /// Edges reaching outside the piece, untested.
    deferred: Vec<u32>,
    /// Facets changed, two per flip.
    touched: Vec<u32>,
}

impl Piece<'_> {
    /// Position in this piece of the facet of half-edge `h`, if it is here.
    #[inline]
    fn find(&self, h: u32) -> Option<usize> {
        let i = ((h >> 2) as usize).wrapping_sub(self.base);
        (i < self.corners.len()).then_some(i)
    }

    /// Flip bad edges among `todo`, and any that turn bad, until none is left.
    fn repair(&mut self, mut todo: Vec<u32>) -> Result<Flips, Broken> {
        let mut out = Flips::default();
        let limit = 64 + 16 * self.corners.len();
        while let Some(h) = todo.pop() {
            let i = (h >> 2) as usize - self.base;
            let (e, tv, ta) = ((h & 3) as usize, self.corners[i], self.links[i]);
            let o = ta[e];
            let Some(j) = self.find(o) else {
                out.deferred.push(h);
                continue;
            };
            let (f, uv, ua) = ((o & 3) as usize, self.corners[j], self.links[j]);
            let (a, b, c) = (tv[e], tv[(e + 1) % 3], tv[(e + 2) % 3]);
            let d = uv[(f + 2) % 3];
            if !facet(self.p, tv).sees(self.p, self.ids, &self.p[d as usize], d) {
                continue;
            }
            // Outer edges a-d, c-a, b-c and d-b, by their far sides.
            let far = [
                ua[(f + 1) % 3],
                ta[(e + 2) % 3],
                ta[(e + 1) % 3],
                ua[(f + 2) % 3],
            ];
            let [Some(ad), Some(ca), Some(bc), Some(db)] = far.map(|x| self.find(x)) else {
                out.deferred.push(h);
                continue;
            };
            let (x, y) = (facet(self.p, [a, d, c]), facet(self.p, [b, c, d]));
            if x.d <= x.err || y.d <= y.err || out.touched.len() > limit {
                return Err(Broken);
            }
            let (t, u) = (h & !3, o & !3);
            (self.corners[i], self.links[i]) = (x.v, [far[0], u + 1, far[1]]);
            (self.corners[j], self.links[j]) = (y.v, [far[2], t + 1, far[3]]);
            for (k, far, near) in [
                (ad, far[0], t),
                (ca, far[1], t + 2),
                (bc, far[2], u),
                (db, far[3], u + 2),
            ] {
                self.links[k][(far & 3) as usize] = near;
                todo.push(near);
            }
            self.vertices[i] = vertex(&x);
            self.vertices[j] = vertex(&y);
            out.touched.extend([t >> 2, u >> 2]);
        }
        Ok(out)
    }
}

impl Moving {
    pub fn new(points: &[[f32; 3]]) -> Result<Self, String> {
        let mut m = Moving::default();
        m.rebuild(points)?;
        Ok(m)
    }

    pub fn diagram(&self) -> &Diagram {
        &self.diagram
    }

    /// Move the sites to `points`, in the order used so far. After an error the
    /// diagram is unspecified, but another update may follow.
    pub fn update(&mut self, points: &[[f32; 3]]) -> Result<Step, String> {
        if self.valid && points.len() == self.diagram.cells.len() {
            if self.links.is_empty() {
                self.link();
            }
            if let Ok(flips) = self.repair(points) {
                return Ok(Step::Repaired { flips });
            }
        }
        self.rebuild(points)?;
        Ok(Step::Rebuilt)
    }

    fn rebuild(&mut self, points: &[[f32; 3]]) -> Result<(), String> {
        self.links.clear();
        self.valid = false;
        run(
            &mut self.space,
            points,
            &mut self.diagram,
            Some(&mut self.corners),
        )?;
        self.valid = true;
        Ok(())
    }

    /// Link facets along the cell loops, which a rebuild leaves in site order.
    fn link(&mut self) {
        let site = &self.space.index.site;
        let Diagram { cells, indices, .. } = &self.diagram;
        let (n, faces) = (site.len(), self.corners.len());
        self.ids.clear();
        self.ids.extend(0..n as u32);
        self.first.resize(n, 0);
        self.degree.resize(n, 0);
        self.links.reserve_exact(faces);
        let corners = &self.corners;
        let corner = |t: u32, g: u32| {
            let v = &corners[t as usize];
            4 * t + (v[1] == g) as u32 + 2 * (v[2] == g) as u32
        };
        let links = Out(self.links.as_mut_ptr().cast::<u32>());
        self.first
            .par_chunks_mut(SITES)
            .zip(self.degree.par_chunks_mut(SITES))
            .enumerate()
            .for_each(|(k, (first, degree))| {
                let links = &links;
                let mut at = cells[site[k * SITES] as u32 as usize].0 as usize;
                for (j, (first, degree)) in first.iter_mut().zip(degree).enumerate() {
                    let g = k * SITES + j;
                    *degree = cells[site[g] as u32 as usize].1;
                    let c = &indices[at..at + *degree as usize];
                    at += c.len();
                    let g = g as u32;
                    *first = corner(c[0], g);
                    let mut h = *first;
                    for i in 1..=c.len() {
                        let next = if i < c.len() { corner(c[i], g) } else { *first };
                        // Each facet's edge into the site leads to the next
                        // facet around it.
                        let e = (h as usize % 4 + 2) % 3;
                        // SAFETY: the loops hold each corner of each facet once,
                        // so each link is written once, and all are.
                        unsafe { links.put(3 * (h >> 2) as usize + e, next) };
                        h = next;
                    }
                }
            });
        // SAFETY: as above.
        unsafe { self.links.set_len(faces) };
    }

    fn repair(&mut self, points: &[[f32; 3]]) -> Result<usize, Broken> {
        let index = &mut self.space.index;
        index
            .pos
            .par_iter_mut()
            .zip(&index.site)
            .with_min_len(SITES)
            .try_for_each(|(p, &s)| {
                let q = points[s as u32 as usize];
                let l = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
                *p = unit(q);
                ((l - 1.0).abs() < 1e-3).then_some(()).ok_or(Broken)
            })?;
        let (p, ids, vertices) = (&index.pos[..], &self.ids[..], &mut self.diagram.vertices);
        let n = p.len();

        // Test every facet and edge as they stand.
        let (corners, links) = (&self.corners, &self.links);
        let tests: Vec<(Vec<u32>, usize)> = vertices
            .par_chunks_mut(PIECE)
            .enumerate()
            .map(|(k, out)| {
                let (mut bad, mut probes) = (Vec::new(), 0);
                for (i, x) in (k * PIECE..).zip(out) {
                    let t = facet(p, corners[i]);
                    if t.d <= t.err {
                        return Err(Broken);
                    }
                    probes += contains_probe(p, &t).ok_or(Broken)? as usize;
                    for (e, &o) in links[i].iter().enumerate() {
                        let h = (4 * i + e) as u32;
                        if h < o {
                            let d = corners[(o >> 2) as usize][(o as usize % 4 + 2) % 3];
                            if t.sees(p, ids, &p[d as usize], d) {
                                bad.push(h);
                            }
                        }
                    }
                    *x = vertex(&t);
                }
                Ok((bad, probes))
            })
            .collect::<Result<_, Broken>>()?;
        let count: usize = tests.iter().map(|t| t.0.len()).sum();
        if tests.iter().map(|t| t.1).sum::<usize>() != 1 || count > n / MAX_BAD {
            return Err(Broken);
        }
        if count == 0 {
            return Ok(0);
        }

        // Flip inside each piece at once, then across pieces.
        let mut done: Vec<Flips> = self
            .corners
            .par_chunks_mut(PIECE)
            .zip(self.links.par_chunks_mut(PIECE))
            .zip(vertices.par_chunks_mut(PIECE))
            .zip(tests)
            .enumerate()
            .map(|(k, (((corners, links), vertices), (bad, _)))| {
                let base = k * PIECE;
                Piece {
                    base,
                    corners,
                    links,
                    vertices,
                    p,
                    ids,
                }
                .repair(bad)
            })
            .collect::<Result<_, Broken>>()?;
        let deferred = done.iter().flat_map(|f| &f.deferred).copied().collect();
        let mut whole = Piece {
            base: 0,
            corners: &mut self.corners,
            links: &mut self.links,
            vertices,
            p,
            ids,
        };
        done.push(whole.repair(deferred)?);
        self.relink(&done);
        Ok(done.iter().map(|f| f.touched.len() / 2).sum())
    }

    /// Update the cell loops after flips. Every site of a flipped pair is still
    /// a corner of some touched facet.
    fn relink(&mut self, done: &[Flips]) {
        let (links, site) = (&self.links, &self.space.index.site);
        let next = |h: u32| links[(h >> 2) as usize][(h as usize % 4 + 2) % 3];
        let n = site.len();
        let mut changed = Vec::new();
        for &t in done.iter().flat_map(|f| &f.touched) {
            for (e, &g) in self.corners[t as usize].iter().enumerate() {
                self.first[g as usize] = 4 * t + e as u32;
                if std::mem::take(&mut self.degree[g as usize]) != 0 {
                    changed.push(g);
                }
            }
        }
        let first = &self.first;
        let Diagram { cells, indices, .. } = &mut self.diagram;
        let total = 6 * n - 12;
        if changed.len() <= n / MAX_PATCH {
            // A loop that grows moves to the end; compact when that is full.
            indices.reserve_exact((total + 2 * n).saturating_sub(indices.len()));
            let mut at = indices.len();
            let moved: Vec<(u32, u32, u32)> = changed
                .par_iter()
                .with_min_len(1024)
                .map(|&g| {
                    let h0 = first[g as usize];
                    let (mut h, mut len) = (next(h0), 1);
                    while h != h0 {
                        (h, len) = (next(h), len + 1);
                    }
                    let (start, old) = cells[site[g as usize] as u32 as usize];
                    (g, if len > old { u32::MAX } else { start }, len)
                })
                .collect();
            let place = |&(g, start, len): &(u32, u32, u32)| {
                self.degree[g as usize] = len;
                let grown = start == u32::MAX;
                let start = if grown { at as u32 } else { start };
                at += if grown { len as usize } else { 0 };
                cells[site[g as usize] as u32 as usize] = (start, len);
                (g, start, len)
            };
            let moved: Vec<_> = moved.iter().map(place).collect();
            if at <= indices.capacity() {
                let ip = Out(indices.as_mut_ptr());
                moved
                    .par_iter()
                    .with_min_len(1024)
                    .for_each(|&(g, start, len)| {
                        let (ip, mut h) = (&ip, first[g as usize]);
                        for i in start..start + len {
                            // SAFETY: within capacity; loops do not overlap.
                            unsafe { ip.put(i as usize, h >> 2) };
                            h = next(h);
                        }
                    });
                // SAFETY: the grown loops fill everything up to `at`.
                unsafe { indices.set_len(at) };
                return;
            }
        }
        let lens: Vec<u32> = self
            .degree
            .par_chunks_mut(SITES)
            .enumerate()
            .map(|(k, degree)| {
                for (d, &h0) in degree.iter_mut().zip(&first[k * SITES..]) {
                    if *d == 0 {
                        let mut h = h0;
                        loop {
                            *d += 1;
                            h = next(h);
                            if h == h0 {
                                break;
                            }
                        }
                    }
                }
                degree.iter().sum()
            })
            .collect();
        assert_eq!(lens.iter().sum::<u32>() as usize, total);
        indices.truncate(total);
        let (cp, ip) = (Out(cells.as_mut_ptr()), Out(indices.as_mut_ptr()));
        let degree = &self.degree;
        let mut end = 0u32;
        let starts: Vec<u32> = lens
            .iter()
            .map(|len| {
                end += len;
                end - len
            })
            .collect();
        starts.into_par_iter().enumerate().for_each(|(k, mut at)| {
            let (cp, ip) = (&cp, &ip);
            for g in k * SITES..((k + 1) * SITES).min(n) {
                // SAFETY: `site` permutes the cells, and the degrees, whose
                // total was checked, give each loop its own range of indices.
                unsafe { cp.put(site[g] as u32 as usize, (at, degree[g])) };
                let mut h = first[g];
                for _ in 0..degree[g] {
                    unsafe { ip.put(at as usize, h >> 2) };
                    at += 1;
                    h = next(h);
                }
            }
        });
    }
}
