//! Cell adjacency (Voronoi neighbors / Delaunay edges).
//!
//! Built on demand from a computed diagram by pairing shared boundary edges.
//! The neighbor storage mirrors the diagram's cell layout, so entry `k` of a
//! cell's neighbor list is the cell across boundary edge
//! `(vertex_indices[k], vertex_indices[(k + 1) % len])`, and welded twins
//! alias their canonical cell's adjacency exactly like they alias its
//! boundary.

use crate::incidence::{Corner, Faces, Incidence, FEW};
#[cfg(not(feature = "parallel"))]
use crate::serial::*;
use crate::SphericalVoronoi;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// Sentinel for an edge with no paired cell.
///
/// Strictly valid Voronoi diagrams (see [`crate::validation::validate`])
/// contain none. Explicit cell meshes can contain boundary edges after cell
/// elision; malformed or incomplete inputs can expose the sentinel too.
pub const NO_NEIGHBOR: u32 = u32::MAX;

/// Per-cell neighbor lists, aligned with cell boundary edges.
///
/// Neighbor entries are **canonical** cell indices: edges belong to canonical
/// cells, so a welded twin never appears as a neighbor (its canonical cell
/// does), and querying a twin returns its canonical cell's list.
///
/// With the `serde` feature, deserialization is CHECKED (spans must lie
/// inside the neighbor buffer); malformed input fails with an error instead
/// of constructing an adjacency that panics later.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "CellAdjacencyWire"))]
pub struct CellAdjacency {
    cells: Vec<(u32, u16)>,
    neighbors: Vec<u32>,
}

/// Wire mirror for checked deserialization; field names must match
/// [`CellAdjacency`] (the derived `Serialize` defines the format).
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct CellAdjacencyWire {
    cells: Vec<(u32, u16)>,
    neighbors: Vec<u32>,
}

#[cfg(feature = "serde")]
impl TryFrom<CellAdjacencyWire> for CellAdjacency {
    type Error = String;

    fn try_from(w: CellAdjacencyWire) -> Result<Self, String> {
        for (i, &(start, len)) in w.cells.iter().enumerate() {
            let end = start.checked_add(len as u32).ok_or_else(|| {
                format!("adjacency cell {i} span start {start} + len {len} overflows u32")
            })?;
            if len != 0 && end as usize > w.neighbors.len() {
                return Err(format!(
                    "adjacency cell {i} span [{start}..+{len}) exceeds neighbor buffer len {}",
                    w.neighbors.len()
                ));
            }
        }
        Ok(CellAdjacency {
            cells: w.cells,
            neighbors: w.neighbors,
        })
    }
}

impl CellAdjacency {
    /// Neighbor cells of `cell`, one per boundary edge.
    ///
    /// Entry `k` is the cell across the edge from boundary vertex `k` to
    /// vertex `k + 1` (cyclic), or [`NO_NEIGHBOR`] for a defective edge.
    ///
    /// # Panics
    ///
    /// Panics if `cell >= self.num_cells()`. Use [`Self::get_neighbors_of`]
    /// for checked access to user-supplied indices.
    #[inline]
    #[track_caller]
    pub fn neighbors_of(&self, cell: usize) -> &[u32] {
        let (start, len) = self.cells[cell];
        if len == 0 {
            return &[];
        }
        &self.neighbors[start as usize..start as usize + len as usize]
    }

    /// Checked form of [`Self::neighbors_of`]: `None` when `cell` is out of
    /// bounds.
    #[inline]
    pub fn get_neighbors_of(&self, cell: usize) -> Option<&[u32]> {
        (cell < self.cells.len()).then(|| self.neighbors_of(cell))
    }

    /// Number of cells (same as the source diagram).
    #[inline]
    pub fn num_cells(&self) -> usize {
        self.cells.len()
    }

    /// True when every edge has a paired neighbor (no [`NO_NEIGHBOR`]
    /// entries). Always true for strictly valid spherical diagrams. A cell
    /// mesh with an exposed boundary after elision is incomplete.
    pub fn is_complete(&self) -> bool {
        (0..self.cells.len()).all(|cell| {
            self.neighbors_of(cell)
                .iter()
                .all(|&neighbor| neighbor != NO_NEIGHBOR)
        })
    }
}

/// Shared adjacency construction over raw cell layout: ranges into the flat
/// index buffer plus the weld-canonical mapping. Both Voronoi diagrams and
/// explicitly elided cell meshes use this combinatorial core.
pub(crate) fn build_adjacency_from_parts(
    num_cells: usize,
    num_vertices: usize,
    cell_range: impl Fn(usize) -> (u32, u16) + Sync,
    cell_indices: &[u32],
    canonical: impl Fn(usize) -> usize + Sync,
) -> CellAdjacency {
    // The adjacency mirrors the diagram's cell layout (including weld
    // aliasing), so twins share their canonical cell's neighbor slice.
    let cells: Vec<(u32, u16)> = (0..num_cells).into_par_iter().map(&cell_range).collect();
    let faces = Faces::new(num_cells, cell_indices.len(), &cell_range, |i| {
        canonical(i) == i
    });
    let corners = Incidence::new(&faces, cell_indices, num_vertices)
        .expect("cells only refer to existing vertices");
    let few = |v: u32| corners.at(v as usize).len() <= FEW;
    // Edges between two vertices with many corners, by their ends.
    let mut long: FxHashMap<(u32, u32), Vec<u32>> = FxHashMap::default();
    for v in (0..num_vertices as u32).filter(|&v| !few(v)) {
        for c in corners.at(v as usize) {
            if c.next != v && !few(c.next) {
                let ends = (v.min(c.next), v.max(c.next));
                long.entry(ends).or_default().push(c.face);
            }
        }
    }
    let mut neighbors = vec![NO_NEIGHBOR; faces.end()];
    faces.fill(&mut neighbors, |face, out| {
        let boundary = &cell_indices[faces.span(face)];
        for (k, out) in out.iter_mut().enumerate() {
            let a = boundary[k];
            let b = boundary[if k + 1 == boundary.len() { 0 } else { k + 1 }];
            let other = if a == b {
                None
            } else if few(a) {
                across(corners.at(a as usize), face, b)
            } else if few(b) {
                across(corners.at(b as usize), face, a)
            } else {
                match long[&(a.min(b), a.max(b))][..] {
                    [one, other] => Some(if one == face { other } else { one }),
                    _ => None,
                }
            };
            if let Some(other) = other {
                *out = faces.cell(other);
            }
        }
    });
    CellAdjacency { cells, neighbors }
}

/// The face that shares with `face` the edge between a vertex, given by its
/// corners, and `end`. Exactly two uses make a properly shared edge; an exposed
/// cell-mesh boundary or a defective edge has no such face.
fn across(corners: &[Corner], face: u32, end: u32) -> Option<u32> {
    let (mut uses, mut other) = (0, face);
    for c in corners {
        for used in [c.prev == end, c.next == end] {
            if used {
                uses += 1;
                if c.face != face {
                    other = c.face;
                }
            }
        }
    }
    (uses == 2).then_some(other)
}

impl SphericalVoronoi {
    /// Build the cell adjacency (Voronoi neighbor graph / Delaunay edges).
    ///
    /// Linear in the number of boundary edges, and independent of the main
    /// computation. The adjacency of cell `i` is aligned with its
    /// boundary: `adjacency.neighbors_of(i)[k]` lies across the edge
    /// `(cell(i).vertex_indices[k], cell(i).vertex_indices[k + 1])` (cyclic).
    ///
    /// The undirected neighbor pairs `(i, neighbors_of(i)[k])` over canonical
    /// cells are exactly the Delaunay edges of the generator set.
    pub fn build_adjacency(&self) -> CellAdjacency {
        build_adjacency_from_parts(
            self.num_cells(),
            self.num_vertices(),
            |i| (self.cell_start(i), self.cell(i).len() as u16),
            self.cell_indices_raw(),
            |i| self.canonical_cell_index(i),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completeness_ignores_gaps_outside_live_cell_spans() {
        let mut adjacency = CellAdjacency {
            cells: vec![(1, 2), (4, 1)],
            neighbors: vec![NO_NEIGHBOR, 1, 0, NO_NEIGHBOR, 0],
        };
        assert!(adjacency.is_complete());

        adjacency.neighbors[2] = NO_NEIGHBOR;
        assert!(!adjacency.is_complete());
    }

    /// Against pairing all edge uses in a map, on random cells that share edges
    /// in every wrong way, with few vertices so that some have many corners.
    #[test]
    fn matches_pairing_all_edges_of_malformed_cells() {
        let mut state = 3u64;
        let mut below = |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % n
        };
        let (mut paired, mut long) = (0, 0);
        for case in 0..600 {
            let num_vertices = [3, 12, 60, 400][case % 4];
            let mut indices: Vec<u32> = Vec::new();
            let mut cells = Vec::new();
            for _ in 0..below(120) + 1 {
                let len = below(7);
                cells.push((indices.len() as u32, len as u16));
                // Often share an edge with an earlier cell, or meet a hub.
                for k in 0..len {
                    let old = indices.len().checked_sub(5 + k).map(|i| indices[i]);
                    indices.push(match (below(4), old) {
                        (0 | 1, Some(old)) => old,
                        (2, _) => below(2) as u32,
                        _ => below(num_vertices) as u32,
                    });
                }
            }
            if case % 3 == 0 {
                // Storage need not be in cell order, nor disjoint.
                let (a, b) = (below(cells.len()), below(cells.len()));
                cells.swap(a, b);
                cells[b] = cells[below(cells.len())];
            }
            let welded = |i: usize| {
                if case % 5 == 0 && i % 7 == 1 {
                    i - 1
                } else {
                    i
                }
            };
            let adjacency = build_adjacency_from_parts(
                cells.len(),
                num_vertices,
                |i| cells[welded(i)],
                &indices,
                welded,
            );

            let mut uses = std::collections::BTreeMap::<_, Vec<(usize, usize)>>::new();
            let mut want: Vec<Vec<u32>> = cells
                .iter()
                .map(|&(_, len)| vec![NO_NEIGHBOR; len as usize])
                .collect();
            for i in (0..cells.len()).filter(|&i| welded(i) == i) {
                let (start, len) = (cells[i].0 as usize, cells[i].1 as usize);
                for k in 0..len {
                    let (a, b) = (indices[start + k], indices[start + (k + 1) % len]);
                    if a != b {
                        uses.entry((a.min(b), a.max(b))).or_default().push((i, k));
                    }
                }
            }
            for uses in uses.values() {
                long += usize::from(uses.len() > 2);
                if let [(i, k), (j, l)] = uses[..] {
                    want[i][k] = j as u32;
                    want[j][l] = i as u32;
                    paired += 1;
                }
            }
            // Cells that share storage share its neighbors, which a diagram
            // only has for welded twins.
            let aliased = |i: usize| {
                (0..cells.len()).any(|j| j != i && welded(j) == j && cells[j] == cells[i])
            };
            for i in 0..cells.len() {
                if !aliased(welded(i)) {
                    assert_eq!(adjacency.neighbors_of(i), want[welded(i)], "case {case}");
                }
            }
        }
        assert!(paired > 1_000 && long > 1_000, "{paired} {long}");
    }
}
