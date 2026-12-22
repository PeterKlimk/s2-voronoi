//! Geometric measures of cells: spherical area and centroid.
//!
//! Computed on demand in f64 from the stored f32 geometry. Welded twins
//! alias their canonical cell's boundary and therefore report the same
//! measures.

#[cfg(not(feature = "parallel"))]
use crate::serial::*;
use crate::spherical_arc::{resolve_owner_arc, OwnerArc};
use crate::tolerances::{
    ANTIPODAL_DOT_EPS, CENTROID_EDGE_CROSS_LEN_FLOOR, CENTROID_INTEGRAL_LEN_FLOOR,
};
use crate::{SpherePoint, SphericalVoronoi};
use glam::DVec3;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

type OwnerPairs = FxHashMap<u64, [u32; 2]>;

#[inline]
fn dvec(v: SpherePoint) -> DVec3 {
    DVec3::new(v.x() as f64, v.y() as f64, v.z() as f64)
}

#[inline]
fn edge_key(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    ((lo as u64) << 32) | hi as u64
}

#[inline]
fn near_pi_dot(dot: f64) -> bool {
    dot <= -1.0 + ANTIPODAL_DOT_EPS as f64
}

#[inline]
fn solid_angle(a: DVec3, b: DVec3, c: DVec3) -> f64 {
    solid_angle_with_bc(a, b, c, b.dot(c))
}

/// `atan(t) / t` for small `t`, given its square.
#[inline]
fn small_atan_ratio(s: f64) -> f64 {
    // The first term left out is below 1e-18.
    let tail = 1.0 / 7.0 - s * (1.0 / 9.0 - s * (1.0 / 11.0 - s * (1.0 / 13.0)));
    1.0 - s * (1.0 / 3.0 - s * (1.0 / 5.0 - s * tail))
}

/// `atan2(y, x)`, quickly when that is small.
#[inline]
fn angle(y: f64, x: f64) -> f64 {
    let t = y / x;
    if x > 0.0 && t * t < 1e-3 {
        t * small_atan_ratio(t * t)
    } else {
        y.atan2(x)
    }
}

/// `atan2(y, x) / y`, given the square of a positive `y`.
///
/// Like `atan2`, this must not assume that `(x, y)` has unit length: stored
/// vertices are only as close to the sphere as f32 allows, and the edges of a
/// small cell nearly cancel in its centroid.
#[inline]
fn angle_over_y(y2: f64, x: f64) -> f64 {
    let s = y2 / (x * x);
    if x > 0.0 && s < 1e-3 {
        small_atan_ratio(s) / x
    } else {
        let y = y2.sqrt();
        y.atan2(x) / y
    }
}

#[inline]
fn solid_angle_with_bc(a: DVec3, b: DVec3, c: DVec3, bc: f64) -> f64 {
    let det = a.dot(b.cross(c));
    let denom = 1.0 + a.dot(b) + bc + c.dot(a);
    2.0 * angle(det, denom)
}

/// Scan the diagram only after a near-pi edge has actually been observed.
/// The requested set is normally tiny, so this avoids retaining or sorting a
/// full halfedge adjacency solely for rare conditioned measure calls.
fn resolve_owner_pairs(diagram: &SphericalVoronoi, requested: &FxHashSet<u64>) -> OwnerPairs {
    let mut pairs: OwnerPairs = requested.iter().map(|&key| (key, [u32::MAX; 2])).collect();
    let mut unresolved = pairs.len();
    for cell_idx in 0..diagram.num_cells() {
        if diagram.canonical_cell_index(cell_idx) != cell_idx {
            continue;
        }
        let cell = diagram.cell(cell_idx);
        for k in 0..cell.len() {
            let key = edge_key(
                cell.vertex_indices[k],
                cell.vertex_indices[(k + 1) % cell.len()],
            );
            let Some(owners) = pairs.get_mut(&key) else {
                continue;
            };
            let cell_idx = cell_idx as u32;
            if owners[0] == u32::MAX {
                owners[0] = cell_idx;
            } else if owners[0] != cell_idx && owners[1] == u32::MAX {
                owners[1] = cell_idx;
                unresolved -= 1;
            }
        }
        if unresolved == 0 {
            break;
        }
    }
    pairs
}

fn owner_arc(
    diagram: &SphericalVoronoi,
    a: DVec3,
    b: DVec3,
    key: u64,
    owners: &OwnerPairs,
) -> Option<OwnerArc> {
    let [owner, neighbor] = *owners.get(&key)?;
    if owner == u32::MAX || neighbor == u32::MAX {
        return None;
    }
    resolve_owner_arc(
        a,
        b,
        dvec(diagram.generator(owner as usize)),
        dvec(diagram.generator(neighbor as usize)),
        ANTIPODAL_DOT_EPS as f64,
    )
    .ok()
}

fn collect_near_pi_keys(diagram: &SphericalVoronoi, cells: &[usize]) -> FxHashSet<u64> {
    let mut keys = FxHashSet::default();
    for &cell_idx in cells {
        let cell = diagram.cell(cell_idx);
        for k in 0..cell.len() {
            let ai = cell.vertex_indices[k];
            let bi = cell.vertex_indices[(k + 1) % cell.len()];
            if near_pi_dot(dvec(diagram.vertex(ai as usize)).dot(dvec(diagram.vertex(bi as usize))))
            {
                keys.insert(edge_key(ai, bi));
            }
        }
    }
    keys
}

fn cell_area_pass(
    diagram: &SphericalVoronoi,
    index: usize,
    owners: Option<&OwnerPairs>,
) -> (f64, bool) {
    let cell = diagram.cell(index);
    if cell.len() < 3 {
        return (0.0, false);
    }
    let generator = dvec(diagram.generator(index));
    let mut total = 0.0f64;
    let mut conditioned = false;
    for k in 0..cell.len() {
        let ai = cell.vertex_indices[k];
        let bi = cell.vertex_indices[(k + 1) % cell.len()];
        let a = dvec(diagram.vertex(ai as usize));
        let b = dvec(diagram.vertex(bi as usize));
        let edge_dot = a.dot(b);
        if near_pi_dot(edge_dot) {
            conditioned = true;
            if let Some(arc) =
                owners.and_then(|owners| owner_arc(diagram, a, b, edge_key(ai, bi), owners))
            {
                let midpoint = arc.sample(0.5);
                total += solid_angle(generator, a, midpoint);
                total += solid_angle(generator, midpoint, b);
                continue;
            }
        }
        total += solid_angle_with_bc(generator, a, b, edge_dot);
    }
    (total.abs(), conditioned)
}

fn cell_centroid_pass(
    diagram: &SphericalVoronoi,
    index: usize,
    owners: Option<&OwnerPairs>,
) -> (SpherePoint, bool) {
    let cell = diagram.cell(index);
    let generator = diagram.generator(index);
    if cell.len() < 3 {
        return (generator, false);
    }

    let mut integral = DVec3::ZERO;
    let mut conditioned = false;
    for k in 0..cell.len() {
        let ai = cell.vertex_indices[k];
        let bi = cell.vertex_indices[(k + 1) % cell.len()];
        let a = dvec(diagram.vertex(ai as usize));
        let b = dvec(diagram.vertex(bi as usize));
        let edge_dot = a.dot(b);
        if near_pi_dot(edge_dot) {
            conditioned = true;
            if let Some(arc) =
                owners.and_then(|owners| owner_arc(diagram, a, b, edge_key(ai, bi), owners))
            {
                integral += arc.oriented_normal * arc.angle * 0.5;
                continue;
            }
        }

        let cross = a.cross(b);
        let sine2 = cross.length_squared();
        if sine2 <= CENTROID_EDGE_CROSS_LEN_FLOOR * CENTROID_EDGE_CROSS_LEN_FLOOR {
            continue;
        }
        integral += cross * angle_over_y(sine2, edge_dot) * 0.5;
    }

    let len = integral.length();
    if len <= CENTROID_INTEGRAL_LEN_FLOOR {
        return (generator, conditioned);
    }
    let mut centroid = integral / len;
    if centroid.dot(dvec(generator)) < 0.0 {
        centroid = -centroid;
    }
    (SpherePoint::from_direction_dvec3(centroid), conditioned)
}

impl SphericalVoronoi {
    /// Spherical (solid-angle) area of a cell, in steradians.
    ///
    /// The sum over canonical cells of a strictly valid diagram is `4π`.
    /// Computed as a generator-centered fan of signed spherical triangles in
    /// f64. A near-semicircle boundary edge is split at its owner-plane
    /// midpoint so no triangle depends on an ill-conditioned endpoint cross.
    /// Cells with fewer than 3 vertices report zero area.
    /// Ordinary cells cost `O(cell degree)`; an observed near-semicircle edge
    /// triggers one cold `O(total halfedges)` owner lookup with sparse memory.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.num_cells()` (see [`Self::cell`]).
    #[track_caller]
    pub fn cell_area(&self, index: usize) -> f64 {
        let index = self.canonical_cell_index(index);
        let (area, conditioned) = cell_area_pass(self, index, None);
        if !conditioned {
            return area;
        }
        let keys = collect_near_pi_keys(self, &[index]);
        let owners = resolve_owner_pairs(self, &keys);
        cell_area_pass(self, index, Some(&owners)).0
    }

    /// Spherical centroid of a cell: the direction of the integral of the
    /// position vector over the cell, projected back onto the sphere.
    ///
    /// This is the target point of Lloyd relaxation (centroidal Voronoi
    /// tessellation): move each generator to its cell centroid and recompute.
    /// Uses the exact boundary integral `∫ p dA = ½ Σ θ_k n̂_k` over the
    /// cell's edges in f64. Near-semicircle edges recover `θ_k` and `n̂_k`
    /// from their two owning generators. Degenerate cells fall back to the
    /// generator itself. Ordinary cells cost `O(cell degree)`; an observed
    /// near-semicircle edge triggers one cold `O(total halfedges)` owner lookup
    /// with sparse memory.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.num_cells()` (see [`Self::cell`]).
    #[track_caller]
    pub fn cell_centroid(&self, index: usize) -> SpherePoint {
        let index = self.canonical_cell_index(index);
        let (centroid, conditioned) = cell_centroid_pass(self, index, None);
        if !conditioned {
            return centroid;
        }
        let keys = collect_near_pi_keys(self, &[index]);
        let owners = resolve_owner_pairs(self, &keys);
        cell_centroid_pass(self, index, Some(&owners)).0
    }

    /// The next generator set of Lloyd relaxation: every cell's centroid,
    /// in input order. Recompute with [`crate::compute`] to complete the step:
    ///
    /// ```ignore
    /// for _ in 0..iters {
    ///     points = compute(&points)?.lloyd_step();
    /// }
    /// ```
    ///
    /// Welded twins report their canonical cell's centroid, so coincident
    /// inputs remain coincident (and re-weld) under relaxation. If any cell
    /// has a near-semicircle edge, the batch resolves all such owners in one
    /// cold linear scan rather than rebuilding adjacency per cell.
    pub fn lloyd_step(&self) -> Vec<SpherePoint> {
        // Twins use the boundary of their canonical cell, which the generator
        // must match in the rare cases that depend on it.
        let (mut centroids, conditioned): (Vec<SpherePoint>, Vec<bool>) = (0..self.num_cells())
            .into_par_iter()
            .with_min_len(1024)
            .map(|index| cell_centroid_pass(self, self.canonical_cell_index(index), None))
            .unzip();
        let conditioned_cells: Vec<usize> = (0..self.num_cells())
            .filter(|&index| conditioned[index] && self.canonical_cell_index(index) == index)
            .collect();

        if !conditioned_cells.is_empty() {
            let keys = collect_near_pi_keys(self, &conditioned_cells);
            let owners = resolve_owner_pairs(self, &keys);
            for &index in &conditioned_cells {
                centroids[index] = cell_centroid_pass(self, index, Some(&owners)).0;
            }
            for index in 0..centroids.len() {
                centroids[index] = centroids[self.canonical_cell_index(index)];
            }
        }
        centroids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_match_the_library_functions() {
        for k in 1..=4_000 {
            // From 1e-9 up to past the switch to the library functions.
            let x = 10f64.powf(-9.0 + k as f64 / 4_000.0 * 8.5);
            let near = |a: f64, b: f64| assert!((a - b).abs() <= 4e-16 * b.abs(), "{x}: {a} {b}");
            near(angle(x, 1.0), x.atan2(1.0));
            near(angle(-x * 3.7, 3.7), (-x * 3.7).atan2(3.7));
            for length in [1.0, 1.0 + 1e-7, 0.3] {
                let (y, x) = (length * x.sin(), length * x.cos());
                near(angle_over_y(y * y, x), y.atan2(x) / y);
            }
        }
        assert_eq!(angle(1.0, -1.0), 1f64.atan2(-1.0));
        assert_eq!(angle_over_y(1.0, 0.0), std::f64::consts::FRAC_PI_2);
    }
}
