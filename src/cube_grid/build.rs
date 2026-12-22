//! Grid build helpers for CubeMapGrid.

use glam::Vec3;

#[cfg(not(feature = "parallel"))]
use crate::serial as rayon;
#[cfg(not(feature = "parallel"))]
use crate::serial::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::{
    cell_to_face_ij, diagonal_from_edge_neighbors, face_uv_to_3d, face_uv_to_cell,
    point_to_face_uv, st_to_uv, step_one, CubeMapGrid, EdgeDir, GridTopology,
};

struct CellBounds {
    centers: Vec<Vec3>,
    center_inv_norms: Vec<f64>,
    cos_radius: Vec<f32>,
    sin_radius: Vec<f32>,
}

/// More chunks than this only add histograms.
const MAX_CHUNKS: usize = 8;

/// Build a conservatively rounded cap directly from the cell's projected
/// corners. Deriving the sine as `sqrt(1 - cos_radius^2)` is ill-conditioned
/// for small cells and loses the entire radius once the cosine rounds to 1.
pub(super) fn conservative_cell_cap(center: Vec3, corners: &[Vec3; 4]) -> (f32, f32) {
    let center = center.as_dvec3();
    let center_norm = center.length();
    let mut farthest_cos = 1.0f64;
    let mut farthest_sin = 0.0f64;

    for &corner in corners {
        let corner = corner.as_dvec3();
        let denominator = center_norm * corner.length();
        let cos = (center.dot(corner) / denominator).clamp(-1.0, 1.0);
        if cos < farthest_cos {
            farthest_cos = cos;
            farthest_sin = center.cross(corner).length() / denominator;
        }
    }

    // Enlarge the angular radius before storing the pair. This covers the
    // small forward-map/grid-wall association error without cancellation.
    let (pad_sin, pad_cos) = (crate::tolerances::GRID_CAP_ANGULAR_PAD as f64).sin_cos();
    let padded_cos = farthest_cos * pad_cos - farthest_sin * pad_sin;
    let padded_sin = farthest_sin * pad_cos + farthest_cos * pad_sin;

    // Step once even when the cast happened to be outward already. Besides
    // absorbing the negligible f64 evaluation error, this makes the stored
    // pair independently directional rather than relying on exact ties.
    let cos_radius = (padded_cos as f32).next_down();
    let sin_radius = (padded_sin as f32).next_up();
    (cos_radius, sin_radius)
}

impl CubeMapGrid {
    /// Build a cube-map grid with 6 * res² cells from points on the unit sphere.
    pub(crate) fn new(points: &[Vec3], res: usize) -> Self {
        assert!(res > 0, "CubeMapGrid requires res > 0");
        assert!(
            u32::try_from(points.len()).is_ok(),
            "CubeMapGrid point count must fit u32 indices"
        );
        let num_cells = 6usize
            .checked_mul(res)
            .and_then(|cells| cells.checked_mul(res))
            .filter(|&cells| cells <= u32::MAX as usize)
            .expect("CubeMapGrid cell count must fit u32 cell identifiers");

        // Each chunk of points counts its own cells, so that chunks can then
        // fill disjoint slots. Slots in a cell are in input order.
        let chunks = rayon::current_num_threads().min(MAX_CHUNKS);
        let chunk = points.len().div_ceil(chunks).max(1);
        let mut parts: Vec<(Vec<u32>, Vec<u32>)> = points
            .par_chunks(chunk)
            .map(|points| {
                let mut counts = vec![0u32; num_cells];
                let cells = points
                    .iter()
                    .map(|&p| {
                        let (face, u, v) = point_to_face_uv(p);
                        let cell = face_uv_to_cell(face, u, v, res) as u32;
                        counts[cell as usize] += 1;
                        cell
                    })
                    .collect();
                (cells, counts)
            })
            .collect();
        let mut cell_offsets = Vec::with_capacity(num_cells + 1);
        let mut next = 0;
        for cell in 0..num_cells {
            cell_offsets.push(next);
            for (_, counts) in &mut parts {
                next += std::mem::replace(&mut counts[cell], next);
            }
        }
        cell_offsets.push(next);

        let mut order: Vec<AtomicU32> = Vec::new();
        order.resize_with(points.len(), AtomicU32::default);
        parts
            .into_par_iter()
            .enumerate()
            .for_each(|(c, (cells, mut slots))| {
                for (j, cell) in cells.into_iter().enumerate() {
                    let slot = &mut slots[cell as usize];
                    order[*slot as usize].store((c * chunk + j) as u32, Relaxed);
                    *slot += 1;
                }
            });
        let point_indices: Vec<u32> = order.into_iter().map(AtomicU32::into_inner).collect();
        let slot_points = point_indices
            .par_iter()
            .map(|&i| points[i as usize])
            .collect();

        CubeMapGrid {
            res,
            cell_offsets,
            point_indices,
            slot_points,
            topology: Self::compute_topology(res),
        }
    }

    fn compute_topology(res: usize) -> GridTopology {
        let bounds = Self::compute_cell_bounds(res);
        GridTopology {
            neighbors: Self::compute_all_neighbors(res),
            cell_centers: bounds.centers,
            cell_center_inv_norms: bounds.center_inv_norms,
            cell_cos_radius: bounds.cos_radius,
            cell_sin_radius: bounds.sin_radius,
        }
    }

    /// Compute 3×3 neighborhood for all cells.
    fn compute_all_neighbors(res: usize) -> Vec<[u32; 9]> {
        let num_cells = 6 * res * res;

        // Compute each cell's 9 neighbors in parallel.
        let results: Vec<[u32; 9]> = (0..num_cells)
            .into_par_iter()
            .map(|cell| {
                let (face, iu, iv) = cell_to_face_ij(cell, res);

                // Fast path for interior cells: all 3×3 neighbors stay on the same face, so we can
                // compute them with simple index arithmetic and avoid cube-edge stitching logic.
                //
                // Margin is 1 cell.
                if res >= 3 && iu >= 1 && iv >= 1 && iu + 1 < res && iv + 1 < res {
                    let center = cell as u32;
                    let left = (cell - 1) as u32;
                    let right = (cell + 1) as u32;
                    let down = (cell - res) as u32;
                    let up = (cell + res) as u32;

                    return [
                        (cell - res - 1) as u32, // down_left
                        down,
                        (cell - res + 1) as u32, // down_right
                        left,
                        center,
                        right,
                        (cell + res - 1) as u32, // up_left
                        up,
                        (cell + res + 1) as u32, // up_right
                    ];
                }

                let center = cell as u32;
                let (lf, lu, lv) = step_one(face, iu, iv, EdgeDir::Left, res);
                let left = (lf * res * res + lv * res + lu) as u32;
                let (rf, ru, rv) = step_one(face, iu, iv, EdgeDir::Right, res);
                let right = (rf * res * res + rv * res + ru) as u32;
                let (df, duu, dvv) = step_one(face, iu, iv, EdgeDir::Down, res);
                let down = (df * res * res + dvv * res + duu) as u32;
                let (uf, uu, uv) = step_one(face, iu, iv, EdgeDir::Up, res);
                let up = (uf * res * res + uv * res + uu) as u32;

                let down_left = diagonal_from_edge_neighbors(center, down, left, res);
                let down_right = diagonal_from_edge_neighbors(center, down, right, res);
                let up_left = diagonal_from_edge_neighbors(center, up, left, res);
                let up_right = diagonal_from_edge_neighbors(center, up, right, res);

                let mut ns = [
                    down_left, down, down_right, left, center, right, up_left, up, up_right,
                ];

                // At tiny resolutions (res <= 2) several 3x3 offsets wrap to
                // the same neighboring face cell; keep the first occurrence
                // and pad the rest so consumers (which already handle the
                // u32::MAX corner padding) never see duplicate ranges.
                for i in 0..9 {
                    if ns[i] == u32::MAX {
                        continue;
                    }
                    for j in (i + 1)..9 {
                        if ns[j] == ns[i] {
                            ns[j] = u32::MAX;
                        }
                    }
                }

                ns
            })
            .collect();

        results
    }

    fn compute_cell_bounds(res: usize) -> CellBounds {
        let num_cells = 6 * res * res;

        // Precompute ST→UV transform for grid lines and cell centers.
        //
        // `st_to_uv` is sqrt-heavy; doing this once avoids ~6 calls per cell.
        let res_f = res as f32;
        let inv_res = 1.0 / res_f;
        let uv_lines: Vec<f32> = (0..=res).map(|i| st_to_uv(i as f32 * inv_res)).collect();
        let uv_centers: Vec<f32> = (0..res)
            .map(|i| st_to_uv((i as f32 + 0.5) * inv_res))
            .collect();

        // Compute cell bounds in parallel (each cell is independent).
        let results: Vec<(Vec3, f64, f32, f32)> = (0..num_cells)
            .into_par_iter()
            .map(|cell| {
                let (face, iu, iv) = cell_to_face_ij(cell, res);

                let uc = uv_centers[iu];
                let vc = uv_centers[iv];
                let center = face_uv_to_3d(face, uc, vc);

                // Cell boundary UV coordinates (grid lines).
                let u0 = uv_lines[iu];
                let u1 = uv_lines[iu + 1];
                let v0 = uv_lines[iv];
                let v1 = uv_lines[iv + 1];

                // The farthest point of a normalized gnomonic rectangle from
                // an interior direction occurs at a corner.
                let projected_corners = [
                    face_uv_to_3d(face, u0, v0),
                    face_uv_to_3d(face, u0, v1),
                    face_uv_to_3d(face, u1, v0),
                    face_uv_to_3d(face, u1, v1),
                ];
                let (cos_radius, sin_radius) = conservative_cell_cap(center, &projected_corners);

                let center_inv_norm = center.as_dvec3().length().recip();
                (center, center_inv_norm, cos_radius, sin_radius)
            })
            .collect();

        // Unzip results into separate vectors.
        let mut centers = Vec::with_capacity(num_cells);
        let mut center_inv_norms = Vec::with_capacity(num_cells);
        let mut cos_r = Vec::with_capacity(num_cells);
        let mut sin_r = Vec::with_capacity(num_cells);
        for (c, inv_norm, cos, sin) in results {
            centers.push(c);
            center_inv_norms.push(inv_norm);
            cos_r.push(cos);
            sin_r.push(sin);
        }

        CellBounds {
            centers,
            center_inv_norms,
            cos_radius: cos_r,
            sin_radius: sin_r,
        }
    }
}
