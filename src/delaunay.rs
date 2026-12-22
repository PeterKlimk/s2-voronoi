//! Delaunay triangulation export: the dual of a computed diagram.
//!
//! A Voronoi vertex is, combinatorially, a Delaunay triangle — the three
//! cells meeting at the vertex are the triangle's corners, and the vertex
//! position is its circumcenter. Since this crate identifies vertices by
//! their generator triple, the triangulation falls out of the stored graph
//! by reading each vertex's incident cells; no new geometry is computed.
//!
//! Triangles are wound **counterclockwise** (viewed from outside the
//! sphere, or in standard right-handed plane axes), matching the
//! delaunator/CGAL convention. Indices are **canonical** cell indices:
//! welded twins never appear (the same convention as `build_adjacency`).
//!
//! Degenerate (cocircular) inputs can leave a vertex with more than three
//! incident cells after its zero-length edges are contracted; such a vertex dualizes
//! to a convex polygon and is fan-triangulated. The choice of fan apex is
//! the only tie-breaking freedom in the output.

use glam::DVec3;

use crate::incidence::{chunks, split, Faces, Incidence};
use crate::policy::REFERENCE_AXIS_COMPONENT_SWITCH_F64;
#[cfg(not(feature = "parallel"))]
use crate::serial::*;
use crate::{SpherePoint, SphericalVoronoi};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

impl SphericalVoronoi {
    /// The Delaunay triangulation of the (canonical) generators: one
    /// triangle per Voronoi vertex, as `[a, b, c]` cell indices wound
    /// counterclockwise viewed from outside the sphere.
    ///
    /// This is the complete dual of the diagram — for a strictly valid
    /// diagram with `c` canonical cells it has exactly `2c - 4` triangles
    /// (cocircular degeneracies are fan-triangulated, preserving the
    /// count). Welded twins do not appear. For non-degenerate vertices, the
    /// triangle edges are exactly the neighbor pairs of
    /// [`Self::build_adjacency`]. A cocircular vertex of degree four or more
    /// adds fan diagonals as deterministic tie-breaking edges; those diagonals
    /// are not Voronoi boundary adjacencies.
    pub fn delaunay_triangles(&self) -> Vec<[u32; 3]> {
        let indices = self.cell_indices_raw();
        let faces = Faces::new(
            self.num_cells(),
            indices.len(),
            |i| (self.cell_start(i), self.cell(i).len() as u16),
            |i| self.canonical_cell_index(i) == i,
        );
        let corners = Incidence::new(&faces, indices, self.num_vertices())
            .expect("cells only refer to existing vertices");
        // In face order, which is close to vertex order.
        let generators: Vec<DVec3> = (0..faces.len() as u32)
            .into_par_iter()
            .map(|face| dvec(self.generator(faces.cell(face) as usize)))
            .collect();

        let vertices: Vec<_> = chunks(self.num_vertices()).collect();
        let sizes: Vec<usize> = vertices
            .par_iter()
            .map(|chunk| {
                let fan = |v| corners.at(v).len().saturating_sub(2);
                chunk.clone().map(fan).sum()
            })
            .collect();
        let mut triangles = vec![[0; 3]; sizes.iter().sum()];
        split(&mut triangles, sizes.into_iter())
            .into_par_iter()
            .zip(vertices)
            .for_each(|(out, chunk)| {
                let mut out = out.iter_mut();
                let mut ring: Vec<(f64, u32)> = Vec::new();
                for v in chunk {
                    let corners = corners.at(v);
                    if corners.len() < 3 {
                        continue;
                    }
                    let p = dvec(self.vertex(v));
                    // Tangent basis at the vertex; generators sorted CCW around
                    // the outward normal are CCW viewed from outside.
                    let e1 = p.cross(reference_axis(p));
                    let e2 = p.cross(e1);
                    ring.clear();
                    ring.extend(corners.iter().map(|c| {
                        let g = generators[c.face as usize];
                        (turn(g.dot(e1), g.dot(e2)), faces.cell(c.face))
                    }));
                    ring.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    // A fan around the first.
                    for (w, out) in ring[1..].windows(2).zip(&mut out) {
                        *out = [ring[0].1, w[0].1, w[1].1];
                    }
                }
            });
        triangles
    }
}

#[inline]
fn dvec(p: SpherePoint) -> DVec3 {
    DVec3::new(p.x() as f64, p.y() as f64, p.z() as f64)
}

/// Increases with the direction of `(x, y)` from -pi to pi, as `atan2` does.
#[inline]
fn turn(x: f64, y: f64) -> f64 {
    let t = 1.0 - x / (x.abs() + y.abs());
    if y < 0.0 {
        -t
    } else {
        t
    }
}

/// Any axis not parallel to `p`, for building a tangent basis.
fn reference_axis(p: DVec3) -> DVec3 {
    if p.x.abs() < REFERENCE_AXIS_COMPONENT_SWITCH_F64 {
        DVec3::X
    } else {
        DVec3::Y
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    /// The corners of a cube have a degree-four vertex over each side.
    #[test]
    fn degree_four_fans_add_a_non_adjacency_diagonal() {
        let s = 1.0f32 / 3.0f32.sqrt();
        let sign = |i: usize, axis: usize| if i >> axis & 1 == 0 { s } else { -s };
        let points: Vec<[f32; 3]> = (0..8)
            .map(|i| [sign(i, 0), sign(i, 1), sign(i, 2)])
            .collect();
        let diagram = crate::compute(&points).unwrap();
        let triangles = diagram.delaunay_triangles();
        assert_eq!(triangles.len(), 12);
        let edges: BTreeSet<(u32, u32)> = triangles
            .iter()
            .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
            .map(|(a, b)| (a.min(b), a.max(b)))
            .collect();
        let adjacency = diagram.build_adjacency();
        let neighbors: BTreeSet<(u32, u32)> = (0..8u32)
            .flat_map(|a| {
                let of = adjacency.neighbors_of(a as usize).iter();
                of.map(move |&b| (a.min(b), a.max(b))).collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(neighbors.len(), 12);
        assert!(neighbors.is_subset(&edges));
        // One diagonal per side.
        let diagonals = edges.difference(&neighbors);
        assert!(diagonals.clone().all(|&(a, b)| (a ^ b).count_ones() == 2));
        assert_eq!(diagonals.count(), 6);
    }
}
