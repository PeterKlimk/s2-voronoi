//! Independent audit of a finished diagram. Uses only the sites and the output
//! cells, never the builder's state.
use crate::geom::*;
use rayon::prelude::*;

#[derive(Debug, Default)]
pub struct Audit {
    pub vertices: usize,
    /// Vertices not shared by exactly three cells (merged cocircular ones).
    pub irregular: usize,
    /// Cell-loop steps whose endpoints do not share a second cell.
    pub broken_edges: usize,
    /// Edges whose opposite site is strictly inside the neighbouring empty
    /// circle, decided exactly. Zero, with Euler, proves global Delaunay.
    pub not_delaunay: usize,
    /// Largest distance from an output vertex to its f64 circumcentre.
    pub max_vertex_error: f64,
    /// Order-independent vertex-key fingerprint, as in `common.hpp`.
    pub fingerprint: (u64, u64),
}

pub fn audit(sites: &[[f32; 3]], verts: &[[f32; 3]], cell: impl Fn(usize) -> Vec<u32>) -> Audit {
    let n = sites.len();
    let mut keys: Vec<[u32; 3]> = vec![[u32::MAX; 3]; verts.len()];
    let mut deg = vec![0u32; verts.len()];
    let cells: Vec<Vec<u32>> = (0..n).map(cell).collect();
    for (g, c) in cells.iter().enumerate() {
        for &v in c {
            let d = &mut deg[v as usize];
            if *d < 3 {
                keys[v as usize][*d as usize] = g as u32;
            }
            *d += 1;
        }
    }
    let mut a = Audit {
        vertices: verts.len(),
        ..Default::default()
    };
    a.irregular = deg.iter().filter(|&&d| d != 3).count();
    let p: Vec<D3> = sites.par_iter().map(|&s| unit(s)).collect();
    for (g, c) in cells.iter().enumerate() {
        for i in 0..c.len() {
            let (u, v) = (c[i] as usize, c[(i + 1) % c.len()] as usize);
            if deg[u] == 3 && deg[v] == 3 {
                let shared = keys[u].iter().filter(|x| keys[v].contains(x)).count();
                a.broken_edges += (shared != 2 || !keys[u].contains(&(g as u32))) as usize;
            }
        }
    }
    let mut tri: Vec<([u32; 3], usize)> = (0..verts.len())
        .filter(|&i| deg[i] == 3)
        .map(|i| (keys[i], i))
        .collect();
    tri.par_iter_mut().for_each(|(k, _)| {
        let [x, y, z] = k.map(|i| p[i as usize]);
        if side(x, y, z, [0.0; 3]) > 0.0 {
            k.swap(1, 2);
        }
    });
    a.max_vertex_error = tri
        .par_iter()
        .map(|(k, i)| {
            let [x, y, z] = k.map(|i| p[i as usize]);
            let c = cross(sub(y, x), sub(z, x));
            let s = 1.0 / dot(c, c).sqrt();
            let v = verts[*i].map(|x| x as f64);
            let e = sub(v, c.map(|x| x * s));
            dot(e, e).sqrt()
        })
        .reduce(|| 0.0, f64::max);
    let mut edges: Vec<(u32, u32, u32, u32)> = tri
        .par_iter()
        .enumerate()
        .flat_map_iter(|(t, (k, _))| {
            let k = *k;
            (0..3).map(move |e| {
                let (x, y) = (k[e], k[(e + 1) % 3]);
                (x.min(y), x.max(y), t as u32, k[(e + 2) % 3])
            })
        })
        .collect();
    edges.par_sort_unstable();
    a.not_delaunay = edges
        .par_windows(2)
        .filter(|w| {
            (w[0].0, w[0].1) == (w[1].0, w[1].1) && {
                let [x, y, z] = tri[w[0].2 as usize].0.map(|i| p[i as usize]);
                side(x, y, z, p[w[1].3 as usize]) > 0.0
            }
        })
        .count();
    let mix = |h: u64, v: u64| {
        h ^ v
            .wrapping_add(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(h << 6)
            .wrapping_add(h >> 2)
    };
    for (k, _) in &tri {
        let mut k = *k;
        k.sort_unstable();
        let h = k
            .iter()
            .fold(0xbb67_ae85_84ca_a73b, |h, &i| mix(h, i as u64));
        a.fingerprint.0 = a.fingerprint.0.wrapping_add(h);
        a.fingerprint.1 ^= h;
    }
    a
}
