//! Query helpers for CubeMapGrid.

mod directed;
mod scratch;
mod shells;
mod stream;

pub(crate) use directed::DirectedEligibility;
pub(crate) use stream::{
    DirectedNeighborBatch, DirectedNeighborBatchSource, DirectedNeighborFrontier,
    DirectedNeighborStream,
};

use glam::Vec3;
use std::sync::Arc;

use super::{face_uv_to_cell, point_to_face_uv, CubeMapGrid, CubeMapGridScratch, GridTopology};

/// Exact nearest-neighbor ordering key carried between selection and consumers.
/// The low word is the grid slot; the high word is the raw bits of the
/// non-negative f32 squared chord, so ascending keys are nearest-first.
pub(crate) type NeighborKey = u64;

#[inline(always)]
pub(crate) fn neighbor_key_slot(key: NeighborKey) -> u32 {
    key as u32
}

#[inline(always)]
pub(crate) fn neighbor_key_dist_sq(key: NeighborKey) -> f32 {
    f32::from_bits((key >> 32) as u32)
}

impl CubeMapGrid {
    /// Get cell index for a point.
    #[inline]
    pub(crate) fn point_to_cell(&self, p: Vec3) -> usize {
        let (face, u, v) = point_to_face_uv(p);
        face_uv_to_cell(face, u, v, self.res)
    }

    /// Get the precomputed cell index for `points[idx]` used to build this grid.
    #[cfg(test)]
    #[inline]
    pub(crate) fn point_index_to_cell(&self, idx: usize) -> usize {
        self.point_cells[idx] as usize
    }

    /// Take the construction-only inverse map so its allocation can be reused
    /// for bin-ordered non-empty cell runs.
    pub(crate) fn take_point_cells(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.point_cells)
    }

    /// Get grid resolution (cells per face).
    #[inline]
    pub(crate) fn res(&self) -> usize {
        self.res
    }

    pub(crate) fn topology_arc(&self) -> Arc<GridTopology> {
        Arc::clone(&self.topology)
    }

    /// Get cell offsets array (length = num_cells + 1).
    #[inline]
    pub(crate) fn cell_offsets(&self) -> &[u32] {
        &self.cell_offsets
    }

    /// Get point indices array (SOA layout, length = n).
    #[inline]
    pub(crate) fn point_indices(&self) -> &[u32] {
        &self.point_indices
    }

    /// Slot-ordered AoS point records (see `cell_points_aos`). `[slot].pos` is an
    /// exact bit copy of `points[point_indices[slot]]` and `[slot].idx` is that
    /// global index, in spatial slot order — a cache-friendly neighbor gather
    /// (position + index in one cache line) for the clip path.
    #[inline]
    pub(crate) fn point_pos_slots(&self) -> &[crate::cube_grid::SlotPoint] {
        debug_assert_eq!(
            self.cell_points_aos.len(),
            self.point_indices.len(),
            "slot-point stream used before finalization"
        );
        &self.cell_points_aos
    }

    /// Get points in a cell.
    // Production consumers moved to raw CSR slices in the shared binning
    // core; tests still use this accessor.
    #[cfg(test)]
    #[inline]
    pub(crate) fn cell_points(&self, cell: usize) -> &[u32] {
        let start = self.cell_offsets[cell] as usize;
        let end = self.cell_offsets[cell + 1] as usize;
        &self.point_indices[start..end]
    }

    /// Get the 9 neighbor cells (including self) for a cell.
    #[inline]
    pub(crate) fn cell_neighbors(&self, cell: usize) -> &[u32; 9] {
        &self.topology.neighbors[cell]
    }

    /// Materialize the optional dense-cell side index on this grid's current
    /// slot/cell layout. The compute pipeline calls this only after occupancy
    /// feedback and preprocessing select the retained grid.
    pub(crate) fn build_dense_index(&mut self) {
        self.dense_index = super::dense::DenseCellIndex::build(
            &self.cell_offsets,
            &self.cell_points_x,
            &self.cell_points_y,
            &self.cell_points_z,
            crate::policy::DENSE_CELL_THRESHOLD,
        );
    }

    /// Suggested dense-cell band gather radius for `cell` targeting
    /// `target_count` nearest neighbors, or `None` when `cell` has no dense
    /// sub-index (the common case). See `dense::DenseCellIndex::band_radius`.
    #[inline]
    pub(crate) fn dense_band_radius(&self, cell: u32, target_count: usize) -> Option<f32> {
        self.dense_index
            .as_ref()
            .and_then(|idx| idx.band_radius(cell, target_count))
    }

    /// Fill `out` with `cell`'s SoA slots whose dominant-axis coordinate lies
    /// within `radius` of the query — a superset of all points within Euclidean
    /// `radius`. Clears `out` and leaves it empty when `cell` is not dense.
    #[inline]
    pub(crate) fn dense_band_slots(
        &self,
        cell: u32,
        qx: f32,
        qy: f32,
        qz: f32,
        radius: f32,
        out: &mut Vec<u32>,
    ) {
        match self.dense_index.as_ref() {
            Some(idx) => idx.band_slots(cell, qx, qy, qz, radius, out),
            None => out.clear(),
        }
    }

    /// Get the ring-2 cells (Chebyshev distance 2) for a cell.
    #[inline]
    pub(crate) fn cell_ring2(&self, cell: usize) -> &[u32] {
        let len = self.topology.ring2_lens[cell] as usize;
        &self.topology.ring2[cell][..len]
    }

    /// Get the u-grid-line plane normal for a face at a given line index.
    ///
    /// Indexed by `face * (res + 1) + line`, where `line ∈ [0, res]`.
    #[inline]
    pub(crate) fn face_u_line_plane(&self, face: usize, line: usize) -> Vec3 {
        debug_assert!(face < 6, "invalid face {}", face);
        debug_assert!(
            line <= self.res,
            "invalid u line {} (res={})",
            line,
            self.res
        );
        self.topology.u_line_planes[face * (self.res + 1) + line]
    }

    /// Get the v-grid-line plane normal for a face at a given line index.
    ///
    /// Indexed by `face * (res + 1) + line`, where `line ∈ [0, res]`.
    #[inline]
    pub(crate) fn face_v_line_plane(&self, face: usize, line: usize) -> Vec3 {
        debug_assert!(face < 6, "invalid face {}", face);
        debug_assert!(
            line <= self.res,
            "invalid v line {} (res={})",
            line,
            self.res
        );
        self.topology.v_line_planes[face * (self.res + 1) + line]
    }

    /// Create a reusable scratch buffer for fast repeated queries.
    pub(crate) fn make_scratch(&self) -> CubeMapGridScratch {
        CubeMapGridScratch::new(6 * self.res * self.res)
    }

    /// Conservative lower bound on squared Euclidean distance from `query` to any point in `cell`.
    ///
    /// Uses a spherical cap that contains the cell and triangle inequality on the sphere.
    #[inline]
    pub(in crate::cube_grid) fn cell_min_dist_sq(
        &self,
        query_unit: glam::DVec3,
        cell: usize,
    ) -> f32 {
        // Evaluate the angular center distance from normalized promoted-f32
        // vectors. A raw f32 center dot can round to exactly -1 for a merely
        // near-antipodal query; deriving sin(d) from that endpoint loses an
        // O(sqrt(f32::EPSILON)) transverse term that no fixed O(epsilon)
        // export pad can cover.
        let center = self.topology.cell_centers[cell].as_dvec3();
        let cos_d =
            (query_unit.dot(center) * self.topology.cell_center_inv_norms[cell]).clamp(-1.0, 1.0);

        // Rederive the cosine from the (padded) sine: the stored f32 cosine
        // is only good to an absolute ~6e-8, which swamps squared distances
        // on fine grids.
        let sin_r = self.topology.cell_sin_radius[cell] as f64;
        let cos_r = (1.0 - sin_r * sin_r)
            .max(0.0)
            .sqrt()
            .copysign(self.topology.cell_cos_radius[cell] as f64);

        // If the query direction is within the cell's cap, the minimum distance can be 0.
        if cos_d > cos_r {
            return 0.0;
        }

        // cos(d - r) = cos d cos r + sin d sin r
        let sin_d = (1.0 - cos_d * cos_d).max(0.0).sqrt();
        let max_dot_upper = (cos_d * cos_r + sin_d * sin_r).clamp(-1.0, 1.0);
        ((2.0 - 2.0 * max_dot_upper) * (1.0 - crate::tolerances::GRID_DIST_SQ_RELATIVE_PAD)) as f32
    }
}

#[cfg(test)]
mod neighbor_key_tests {
    use super::{neighbor_key_dist_sq, neighbor_key_slot, NeighborKey};

    fn encode(dist_sq: f32, slot: u32) -> NeighborKey {
        (u64::from(dist_sq.to_bits()) << 32) | u64::from(slot)
    }

    #[test]
    fn neighbor_key_codec_preserves_distance_bits_and_slot_ties() {
        for dist_sq in [0.0, f32::from_bits(1), 1e-12, 0.5, 4.0] {
            for slot in [0, 1, u32::MAX] {
                let key = encode(dist_sq, slot);
                assert_eq!(neighbor_key_dist_sq(key).to_bits(), dist_sq.to_bits());
                assert_eq!(neighbor_key_slot(key), slot);
            }
        }

        assert!(encode(0.5, 3) < encode(0.75, 3));
        assert!(encode(0.5, 3) < encode(0.5, 4));
    }
}
