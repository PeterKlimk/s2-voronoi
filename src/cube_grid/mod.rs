//! Cube-map spatial index for point location on the unit sphere.
//!
//! The grid projects the sphere onto six cube faces, subdivides each face, and
//! stores generators in cell order. A query scans shells of cells around its
//! own until no farther cell can hold a nearer generator.

mod build;
mod nearest;
mod projection;

use projection::{cell_to_face_ij, face_uv_to_3d, face_uv_to_cell, point_to_face_uv, st_to_uv};

use glam::Vec3;

pub(crate) use nearest::CubeMapGridScratch;

struct GridTopology {
    /// Each cell with its up to 8 neighbors; `u32::MAX` pads.
    neighbors: Vec<[u32; 9]>,
    cell_centers: Vec<Vec3>,
    cell_center_inv_norms: Vec<f64>,
    cell_cos_radius: Vec<f32>,
    cell_sin_radius: Vec<f32>,
}

/// Cube-map spatial grid for points on unit sphere.
pub(crate) struct CubeMapGrid {
    res: usize,
    /// First slot of each cell, plus the number of points.
    cell_offsets: Vec<u32>,
    /// By slot: index of the point, and its position.
    point_indices: Vec<u32>,
    slot_points: Vec<Vec3>,
    topology: GridTopology,
}

#[derive(Clone, Copy, Debug)]
enum EdgeDir {
    Left,
    Right,
    Down,
    Up,
}

#[inline]
fn cross_face_edge(
    face: usize,
    iu: usize,
    iv: usize,
    dir: EdgeDir,
    res: usize,
) -> (usize, usize, usize) {
    let last = res - 1;
    let iu_flip = last - iu;
    let iv_flip = last - iv;

    match (face, dir) {
        (0, EdgeDir::Left) => (4, last, iv),
        (0, EdgeDir::Right) => (5, 0, iv),
        (0, EdgeDir::Down) => (3, last, iu_flip),
        (0, EdgeDir::Up) => (2, last, iu),
        (1, EdgeDir::Left) => (5, last, iv),
        (1, EdgeDir::Right) => (4, 0, iv),
        (1, EdgeDir::Down) => (3, 0, iu),
        (1, EdgeDir::Up) => (2, 0, iu_flip),
        (2, EdgeDir::Left) => (1, iv_flip, last),
        (2, EdgeDir::Right) => (0, iv, last),
        (2, EdgeDir::Down) => (4, iu, last),
        (2, EdgeDir::Up) => (5, iu_flip, last),
        (3, EdgeDir::Left) => (1, iv, 0),
        (3, EdgeDir::Right) => (0, iv_flip, 0),
        (3, EdgeDir::Down) => (5, iu_flip, 0),
        (3, EdgeDir::Up) => (4, iu, 0),
        (4, EdgeDir::Left) => (1, last, iv),
        (4, EdgeDir::Right) => (0, 0, iv),
        (4, EdgeDir::Down) => (3, iu, last),
        (4, EdgeDir::Up) => (2, iu, 0),
        (5, EdgeDir::Left) => (0, last, iv),
        (5, EdgeDir::Right) => (1, 0, iv),
        (5, EdgeDir::Down) => (3, iu_flip, 0),
        (5, EdgeDir::Up) => (2, iu_flip, last),
        _ => unreachable!("invalid cube face"),
    }
}

#[inline]
fn step_one(face: usize, iu: usize, iv: usize, dir: EdgeDir, res: usize) -> (usize, usize, usize) {
    match dir {
        EdgeDir::Left => {
            if iu > 0 {
                (face, iu - 1, iv)
            } else {
                cross_face_edge(face, iu, iv, dir, res)
            }
        }
        EdgeDir::Right => {
            if iu + 1 < res {
                (face, iu + 1, iv)
            } else {
                cross_face_edge(face, iu, iv, dir, res)
            }
        }
        EdgeDir::Down => {
            if iv > 0 {
                (face, iu, iv - 1)
            } else {
                cross_face_edge(face, iu, iv, dir, res)
            }
        }
        EdgeDir::Up => {
            if iv + 1 < res {
                (face, iu, iv + 1)
            } else {
                cross_face_edge(face, iu, iv, dir, res)
            }
        }
    }
}

#[inline]
fn diagonal_from_edge_neighbors(center: u32, a: u32, b: u32, res: usize) -> u32 {
    #[inline]
    fn step_cell(cell: u32, dir: EdgeDir, res: usize) -> u32 {
        let (face, iu, iv) = cell_to_face_ij(cell as usize, res);
        let (nf, nu, nv) = step_one(face, iu, iv, dir, res);
        (nf * res * res + nv * res + nu) as u32
    }

    let a_edges = [
        step_cell(a, EdgeDir::Left, res),
        step_cell(a, EdgeDir::Right, res),
        step_cell(a, EdgeDir::Down, res),
        step_cell(a, EdgeDir::Up, res),
    ];
    let b_edges = [
        step_cell(b, EdgeDir::Left, res),
        step_cell(b, EdgeDir::Right, res),
        step_cell(b, EdgeDir::Down, res),
        step_cell(b, EdgeDir::Up, res),
    ];

    let mut found: Option<u32> = None;
    for cand in a_edges {
        if cand == center || cand == a || cand == b {
            continue;
        }
        if b_edges.contains(&cand) {
            if let Some(prev) = found {
                if prev != cand {
                    return u32::MAX;
                }
            } else {
                found = Some(cand);
            }
        }
    }

    found.unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests;
