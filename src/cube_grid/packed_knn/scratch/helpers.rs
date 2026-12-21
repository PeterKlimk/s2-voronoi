use super::super::super::{cell_to_face_ij, CubeMapGrid};
use crate::sort::sort_small as sort_small_u64;
use glam::Vec3;

#[inline]
pub(super) fn make_dist_key(dist_sq: f32, idx: u32) -> u64 {
    // Non-negative f32 bits already sort ascending. Finite values never have
    // an all-ones high word, so no key collides with the sorting networks'
    // `u64::MAX` padding sentinel.
    debug_assert!(dist_sq.is_finite() && dist_sq.is_sign_positive());
    (u64::from(dist_sq.to_bits()) << 32) | u64::from(idx)
}

#[inline]
pub(super) fn sort_keys_u64(keys: &mut [u64]) {
    // Sorting networks own the measured small-N regime; larger slices keep the
    // standard unstable sort. See
    // docs/performance.md#source-pinned-performance-decisions.
    if keys.len() <= 35 {
        sort_small_u64(keys);
        return;
    }
    keys.sort_unstable();
}

#[inline]
pub(super) fn key_to_dist_sq(key: u64) -> f32 {
    crate::cube_grid::neighbor_key_dist_sq(key)
}

#[inline]
pub(super) fn security_planes_3x3_interior(cell: usize, grid: &CubeMapGrid) -> Option<[Vec3; 4]> {
    let res = grid.res;
    if res < 3 {
        return None;
    }

    // 3x3 neighborhood stays on a single face iff the center cell is not on the face boundary.
    let (face, iu, iv) = cell_to_face_ij(cell, res);
    if iu < 1 || iv < 1 || iu + 1 >= res || iv + 1 >= res {
        return None;
    }

    // Outer boundaries for the 3x3 envelope: lines at (iu-1, iu+2) and (iv-1, iv+2).
    let mut planes = [
        grid.face_u_line_plane(face, iu - 1),
        grid.face_u_line_plane(face, iu + 2),
        grid.face_v_line_plane(face, iv - 1),
        grid.face_v_line_plane(face, iv + 2),
    ];

    // Orient all planes so that the interior (containing the cell center) has `n·p >= 0`.
    let center = grid.topology.cell_centers[cell];
    for n in &mut planes {
        if n.dot(center) < 0.0 {
            *n = -*n;
        }
    }

    Some(planes)
}

/// Lower bound on the squared chord from the query to anything outside its
/// 3x3 neighborhood, from the ring-2 cell caps.
#[inline]
pub(super) fn outside_min_dist_sq_xyz(
    qx: f32,
    qy: f32,
    qz: f32,
    ring2: &[u32],
    grid: &CubeMapGrid,
) -> f32 {
    // An empty ring-2 (res <= 2) means the 3x3 neighborhood covers the whole
    // sphere: nothing is outside. Exactly-antipodal candidates sit at this
    // ceiling and are served by the takeover's full re-coverage.
    let mut min_dist_sq = crate::tolerances::MAX_DIST_SQ;
    if ring2.is_empty() {
        return min_dist_sq;
    }
    let query_unit = Vec3::new(qx, qy, qz).as_dvec3().normalize();
    for &cell in ring2 {
        min_dist_sq = min_dist_sq.min(grid.cell_min_dist_sq(query_unit, cell as usize));
        if min_dist_sq <= 0.0 {
            break;
        }
    }
    min_dist_sq
}
