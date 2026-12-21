//! Independent exact audit, using only the sites and the finished output.
use crate::{geom::*, Triangulation, NONE};
use rayon::prelude::*;

/// Prove `t` is the Delaunay triangulation of `p`, up to cocircular ties:
/// consistent adjacency, positive orientation, one convex boundary loop, the
/// Euler count, every site used, and no site inside a neighbour's circle.
pub fn audit(p: &[P2], t: &Triangulation) -> Result<(), String> {
    let v = |h: u32| t.triangles[h as usize / 3][h as usize % 3];
    let next = |h: u32| h / 3 * 3 + (h % 3 + 1) % 3;
    let at = |i: u32| p[i as usize];
    (0..3 * t.triangles.len() as u32)
        .into_par_iter()
        .try_for_each(|h| {
            let tri = t.triangles[h as usize / 3].map(at);
            if h % 3 == 0 && orient(tri[0], tri[1], tri[2]) <= 0.0 {
                return Err(format!("triangle {} is not CCW", h / 3));
            }
            let o = t.adjacent[h as usize / 3][h as usize % 3];
            if o == NONE {
                return Ok(());
            }
            if t.adjacent[o as usize / 3][o as usize % 3] != h
                || v(o) != v(next(h))
                || v(next(o)) != v(h)
            {
                return Err(format!("half-edge {h} is linked wrongly"));
            }
            if in_circle(tri, at(v(next(next(o))))) > 0.0 {
                return Err(format!("half-edge {h} is not Delaunay"));
            }
            Ok(())
        })?;
    let mut used = vec![false; p.len()];
    t.triangles
        .iter()
        .flatten()
        .for_each(|&i| used[i as usize] = true);
    if used.contains(&false) {
        return Err("a site is missing".into());
    }
    let mut succ = vec![NONE; p.len()];
    let mut hull = 0;
    for h in 0..3 * t.triangles.len() as u32 {
        if t.adjacent[h as usize / 3][h as usize % 3] == NONE {
            if succ[v(h) as usize] != NONE {
                return Err("boundary touches itself".into());
            }
            succ[v(h) as usize] = v(next(h));
            hull += 1;
        }
    }
    let start = succ.iter().position(|&s| s != NONE).ok_or("no boundary")? as u32;
    let (mut a, mut steps) = (start, 0);
    loop {
        let b = succ[a as usize];
        if b == NONE || succ[b as usize] == NONE {
            return Err("boundary is open".into());
        }
        if orient(at(a), at(b), at(succ[b as usize])) < 0.0 {
            return Err("boundary is not convex".into());
        }
        steps += 1;
        a = b;
        if a == start {
            break;
        }
    }
    if steps != hull || t.triangles.len() + hull != 2 * p.len() - 2 {
        return Err("Euler count or boundary loop is wrong".into());
    }
    Ok(())
}

fn mix(h: u64, v: u64) -> u64 {
    h ^ v
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2)
}

/// Order-independent fingerprint, identical to `TopologyFingerprint`.
pub fn fingerprint(triangles: impl Iterator<Item = [u32; 3]>) -> (u64, u64) {
    triangles.fold((0, 0), |(sum, xor), mut t| {
        t.sort_unstable();
        let h = t
            .iter()
            .fold(0xbb67_ae85_84ca_a73b, |h, &i| mix(h, i as u64));
        (sum.wrapping_add(h), xor ^ h)
    })
}

pub fn read_points(path: &str) -> Result<Vec<P2>, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    Ok(bytes
        .chunks_exact(16)
        .map(|c| {
            [
                f64::from_le_bytes(c[..8].try_into().unwrap()),
                f64::from_le_bytes(c[8..].try_into().unwrap()),
            ]
        })
        .collect())
}

/// Report one timed run; the fingerprint is computed outside the timing.
pub fn report(backend: &str, n: usize, ms: f64, triangles: Vec<[u32; 3]>) {
    let count = triangles.len();
    let (sum, xor) = fingerprint(triangles.into_iter());
    println!("RESULT backend={backend} n={n} construct_ms={ms:.3} triangles={count} topology={sum:x}:{xor:x}");
}
