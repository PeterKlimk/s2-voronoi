//! Nearest-generator search over growing shells of cells.

use glam::Vec3;

use super::{face_uv_to_cell, point_to_face_uv, CubeMapGrid};

/// Reusable per-query scratch buffers.
///
/// The cells around the last start cell are kept: later queries from the same
/// cell visit them in the same order.
pub(crate) struct CubeMapGridScratch {
    /// Cell visitation stamps for the retained shells.
    visited: Vec<u32>,
    stamp: u32,
    start: u32,
    /// Cells in discovery order.
    cells: Vec<u32>,
    /// Start of every complete shell in `cells`, plus the current end.
    shells: Vec<usize>,
}

impl CubeMapGridScratch {
    fn reset(&mut self, start: u32) {
        if self.stamp == u32::MAX {
            self.visited.fill(0);
            self.stamp = 0;
        }
        self.stamp += 1;
        self.start = start;
        self.cells.clear();
        self.cells.push(start);
        self.shells.clear();
        self.shells.extend([0, 1]);
        self.visited[start as usize] = self.stamp;
    }

    /// Discover cells through shell `shell`.
    fn extend_to(&mut self, grid: &CubeMapGrid, shell: usize) {
        while self.shells.len() <= shell + 1 {
            let last = self.shells.len() - 2;
            for i in self.shells[last]..self.shells[last + 1] {
                for &cell in &grid.topology.neighbors[self.cells[i] as usize] {
                    if cell != u32::MAX && self.visited[cell as usize] != self.stamp {
                        self.visited[cell as usize] = self.stamp;
                        self.cells.push(cell);
                    }
                }
            }
            self.shells.push(self.cells.len());
        }
    }
}

impl CubeMapGrid {
    pub(crate) fn make_scratch(&self) -> CubeMapGridScratch {
        CubeMapGridScratch {
            visited: vec![0; self.topology.neighbors.len()],
            stamp: 0,
            start: u32::MAX,
            cells: Vec::new(),
            shells: Vec::new(),
        }
    }

    pub(super) fn point_to_cell(&self, p: Vec3) -> usize {
        let (face, u, v) = point_to_face_uv(p);
        face_uv_to_cell(face, u, v, self.res)
    }

    /// Index of the point nearest to `query`; `None` only for an empty grid.
    pub(crate) fn nearest(&self, query: Vec3, scratch: &mut CubeMapGridScratch) -> Option<usize> {
        let start = self.point_to_cell(query) as u32;
        if scratch.start != start {
            scratch.reset(start);
        }
        let query_unit = query.as_dvec3().normalize();
        let mut best = (f32::INFINITY, u32::MAX);
        for shell in 0.. {
            scratch.extend_to(self, shell + 1);
            let (lo, hi) = (scratch.shells[shell], scratch.shells[shell + 1]);
            if lo == hi {
                break;
            }
            for &cell in &scratch.cells[lo..hi] {
                let cell = cell as usize;
                let first = self.cell_offsets[cell];
                let slots = first as usize..self.cell_offsets[cell + 1] as usize;
                for (slot, &p) in (first..).zip(&self.slot_points[slots]) {
                    let d = (query - p).length_squared();
                    if d < best.0 || (d == best.0 && slot < best.1) {
                        best = (d, slot);
                    }
                }
            }
            // Cells of the next shell surround everything beyond it.
            let beyond = &scratch.cells[hi..scratch.shells[shell + 2]];
            let bound = beyond.iter().fold(f32::INFINITY, |bound, &cell| {
                bound.min(self.cell_min_dist_sq(query_unit, cell as usize))
            });
            if best.0 <= bound && best.1 != u32::MAX {
                break;
            }
        }
        let slot = (best.1 != u32::MAX).then_some(best.1 as usize)?;
        Some(self.point_indices[slot] as usize)
    }

    /// Conservative lower bound on squared Euclidean distance from `query` to any point in `cell`.
    ///
    /// Uses a spherical cap that contains the cell and triangle inequality on the sphere.
    #[inline]
    pub(super) fn cell_min_dist_sq(&self, query_unit: glam::DVec3, cell: usize) -> f32 {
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
