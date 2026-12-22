//! Which cells meet at each vertex: the table behind adjacency, the Delaunay
//! triangulation and validation.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

#[cfg(not(feature = "parallel"))]
use crate::serial as rayon;
#[cfg(not(feature = "parallel"))]
use crate::serial::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Cells, or vertices, handled at a time.
pub(crate) const CHUNK: usize = 4096;
/// Corners at a vertex that are still worth scanning for each of them. Only
/// vertices equidistant to more sites than this have more.
pub(crate) const FEW: usize = 32;
const NONE: u32 = u32::MAX;

/// The canonical cells of a diagram or mesh.
///
/// They are normally in the order of their boundaries in the index buffer.
/// Construction puts neighbours close together there, whatever the order of the
/// input, so walking faces in this order is kind to the cache. Nothing depends
/// on it for correctness.
pub(crate) struct Faces {
    /// Cell index, and boundary span in the index buffer.
    faces: Vec<(u32, u32, u16)>,
    /// Whether the spans ascend without overlapping.
    ascending: bool,
}

impl Faces {
    /// `span` gives the start and length of a cell's boundary among `indices`
    /// entries.
    pub(crate) fn new(
        num_cells: usize,
        indices: usize,
        span: impl Fn(usize) -> (u32, u16) + Sync,
        canonical: impl Fn(usize) -> bool + Sync,
    ) -> Self {
        // Disjoint spans of three or more entries differ in a third of their
        // start, which sorts them without comparisons.
        let slots = indices / 3 + 1;
        let at: Vec<AtomicU32> = (0..slots)
            .into_par_iter()
            .map(|_| AtomicU32::new(NONE))
            .collect();
        let irregular = AtomicBool::new(false);
        (0..num_cells)
            .into_par_iter()
            .with_min_len(CHUNK)
            .filter(|&cell| canonical(cell))
            .for_each(|cell| {
                let (start, len) = span(cell);
                let slot = at.get(start as usize / 3).filter(|_| len >= 3);
                if slot.is_none_or(|slot| slot.swap(cell as u32, Relaxed) != NONE) {
                    irregular.store(true, Relaxed);
                }
            });
        let face = |cell: u32| {
            let (start, len) = span(cell as usize);
            (cell, start, len)
        };
        let faces: Vec<_> = if irregular.into_inner() {
            let cells = (0..num_cells).filter(|&cell| canonical(cell));
            cells.map(|cell| face(cell as u32)).collect()
        } else {
            let parts: Vec<Vec<_>> = at
                .par_chunks(4 * CHUNK)
                .map(|at| {
                    let cells = at.iter().map(|cell| cell.load(Relaxed));
                    cells.filter(|&cell| cell != NONE).map(face).collect()
                })
                .collect();
            join(&parts)
        };
        let ascending = faces
            .windows(2)
            .all(|w| w[0].1 as usize + w[0].2 as usize <= w[1].1 as usize);
        Self { faces, ascending }
    }

    pub(crate) fn len(&self) -> usize {
        self.faces.len()
    }

    /// Cell index of a face.
    #[inline]
    pub(crate) fn cell(&self, face: u32) -> u32 {
        self.faces[face as usize].0
    }

    #[inline]
    pub(crate) fn span(&self, face: u32) -> Range<usize> {
        let (_, start, len) = self.faces[face as usize];
        start as usize..start as usize + len as usize
    }

    /// End of the last span.
    pub(crate) fn end(&self) -> usize {
        let ends = self.faces.iter().map(|f| f.1 as usize + f.2 as usize);
        ends.max().unwrap_or(0)
    }

    /// All faces, in chunks.
    pub(crate) fn chunks(&self) -> Vec<Range<u32>> {
        chunks(self.len())
            .map(|r| r.start as u32..r.end as u32)
            .collect()
    }

    /// Call `write(face, part)` for every face, where `part` is its span of
    /// `out`.
    pub(crate) fn fill<T: Send>(&self, out: &mut [T], write: impl Fn(u32, &mut [T]) + Sync) {
        if !self.ascending {
            for face in 0..self.len() as u32 {
                write(face, &mut out[self.span(face)]);
            }
            return;
        }
        let mut parts = Vec::new();
        let (mut rest, mut at) = (out, 0);
        for faces in self.chunks() {
            let end = self.span(faces.end - 1).end;
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(end - at);
            parts.push((faces, at, part));
            (rest, at) = (tail, end);
        }
        parts.into_par_iter().for_each(|(faces, at, part)| {
            for face in faces {
                let span = self.span(face);
                write(face, &mut part[span.start - at..span.end - at]);
            }
        });
    }
}

/// `0..n` in chunks.
pub(crate) fn chunks(n: usize) -> impl Iterator<Item = Range<usize>> {
    (0..n).step_by(CHUNK).map(move |i| i..(i + CHUNK).min(n))
}

/// Concatenate in parallel.
fn join<T: Copy + Default + Send + Sync>(parts: &[Vec<T>]) -> Vec<T> {
    let mut out = vec![T::default(); parts.iter().map(Vec::len).sum()];
    split(&mut out, parts.iter().map(Vec::len))
        .into_par_iter()
        .zip(parts)
        .for_each(|(out, part)| out.copy_from_slice(part));
    out
}

/// Cut a slice into consecutive parts of the given lengths.
pub(crate) fn split<T>(mut rest: &mut [T], lengths: impl Iterator<Item = usize>) -> Vec<&mut [T]> {
    lengths
        .map(|len| {
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(len);
            rest = tail;
            part
        })
        .collect()
}

/// One face at one of its vertices, with the vertices before and after it.
#[derive(Clone, Copy)]
pub(crate) struct Corner {
    pub(crate) face: u32,
    pub(crate) prev: u32,
    pub(crate) next: u32,
}

/// The corners at every vertex, in no particular order.
pub(crate) struct Incidence {
    /// First corner of each vertex, and the end.
    first: Vec<AtomicU32>,
    corners: Vec<Corner>,
}

impl Incidence {
    /// `None` if a face refers to a vertex that does not exist.
    pub(crate) fn new(faces: &Faces, indices: &[u32], num_vertices: usize) -> Option<Self> {
        let first: Vec<AtomicU32> = (0..num_vertices + 1)
            .into_par_iter()
            .map(|_| AtomicU32::new(0))
            .collect();
        // A lone thread need not pay for atomic updates.
        let alone = rayon::current_num_threads() == 1;
        let add = |counter: &AtomicU32, x: u32| {
            if alone {
                let old = counter.load(Relaxed);
                counter.store(old.wrapping_add(x), Relaxed);
                old
            } else {
                counter.fetch_add(x, Relaxed)
            }
        };
        let chunks = faces.chunks();
        let valid: Vec<bool> = chunks
            .par_iter()
            .map(|chunk| {
                chunk.clone().all(|face| {
                    indices[faces.span(face)].iter().all(|&v| {
                        let known = (v as usize) < num_vertices;
                        if known {
                            add(&first[v as usize], 1);
                        }
                        known
                    })
                })
            })
            .collect();
        if valid.contains(&false) {
            return None;
        }
        let mut total = 0u32;
        for count in &first {
            total = total.checked_add(count.load(Relaxed))?;
            count.store(total, Relaxed);
        }
        let mut corners = Vec::with_capacity(total as usize);
        let out = crate::tiled::Out(corners.as_mut_ptr());
        chunks.par_iter().for_each(|chunk| {
            let out = &out;
            for face in chunk.clone() {
                let boundary = &indices[faces.span(face)];
                let mut prev = boundary.last().copied().unwrap_or(0);
                for (k, &v) in boundary.iter().enumerate() {
                    let next = boundary[if k + 1 == boundary.len() { 0 } else { k + 1 }];
                    // Filled from the end, so `first` ends up at the start.
                    let slot = add(&first[v as usize], u32::MAX) - 1;
                    // SAFETY: a vertex hands out as many slots as were counted
                    // above, which are its own part of `corners`.
                    unsafe { out.put(slot as usize, Corner { face, prev, next }) };
                    prev = v;
                }
            }
        });
        // SAFETY: the same corners were counted and written.
        unsafe { corners.set_len(total as usize) };
        Some(Self { first, corners })
    }

    #[inline]
    pub(crate) fn at(&self, vertex: usize) -> &[Corner] {
        let end = self.first[vertex + 1].load(Relaxed);
        &self.corners[self.first[vertex].load(Relaxed) as usize..end as usize]
    }
}

/// Union-find that any number of threads may update at once.
pub(crate) struct SharedSets(Vec<AtomicU32>);

impl SharedSets {
    pub(crate) fn new(n: usize) -> Self {
        Self((0..n as u32).into_par_iter().map(AtomicU32::new).collect())
    }

    fn find(&self, mut x: u32) -> u32 {
        loop {
            let parent = self.0[x as usize].load(Relaxed);
            if parent == x {
                return x;
            }
            // Parents only ever move toward the root, so a lost or repeated
            // update is harmless.
            let next = self.0[parent as usize].load(Relaxed);
            self.0[x as usize].store(next, Relaxed);
            x = next;
        }
    }

    /// Join two sets; false if they were one already.
    pub(crate) fn union(&self, a: u32, b: u32) -> bool {
        loop {
            let (a, b) = (self.find(a), self.find(b));
            if a == b {
                return false;
            }
            // Roots link to smaller ones, so no cycle can form.
            let (low, high) = (a.min(b), a.max(b));
            let root = &self.0[high as usize];
            if root.compare_exchange(high, low, Relaxed, Relaxed).is_ok() {
                return true;
            }
        }
    }
}
