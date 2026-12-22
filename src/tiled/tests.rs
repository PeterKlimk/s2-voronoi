use super::*;

/// Independent audit of a finished diagram, from the sites and output cells only.
#[derive(Debug, Default)]
struct Audit {
    vertices: usize,
    /// Vertices not shared by exactly three cells (merged cocircular ones).
    irregular: usize,
    /// Cell-loop steps whose endpoints do not share a second cell.
    broken_edges: usize,
    /// Edges whose opposite site is strictly inside the neighbouring empty
    /// circle, decided exactly. Zero, with Euler, proves global Delaunay.
    not_delaunay: usize,
    /// Largest distance from an output vertex to its f64 circumcentre.
    max_vertex_error: f64,
}

fn audit(sites: &[[f32; 3]], verts: &[[f32; 3]], cell: impl Fn(usize) -> Vec<u32>) -> Audit {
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
    let p: Vec<D3> = sites.iter().map(|&s| unit(s)).collect();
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
    tri.iter_mut().for_each(|(k, i)| {
        let [x, y, z] = k.map(|i| p[i as usize]);
        // The vertex says which way is out, wherever the origin is.
        let v = verts[*i].map(|x| x as f64);
        if dot(cross(sub(y, x), sub(z, x)), v) < 0.0 {
            k.swap(1, 2);
        }
    });
    a.max_vertex_error = tri
        .iter()
        .map(|(k, i)| {
            let [x, y, z] = k.map(|i| p[i as usize]);
            let c = cross(sub(y, x), sub(z, x));
            let s = 1.0 / dot(c, c).sqrt();
            let v = verts[*i].map(|x| x as f64);
            let e = sub(v, c.map(|x| x * s));
            dot(e, e).sqrt()
        })
        .fold(0.0, f64::max);
    let mut edges: Vec<(u32, u32, u32, u32)> = tri
        .iter()
        .enumerate()
        .flat_map(|(t, (k, _))| {
            let k = *k;
            (0..3).map(move |e| {
                let (x, y) = (k[e], k[(e + 1) % 3]);
                (x.min(y), x.max(y), t as u32, k[(e + 2) % 3])
            })
        })
        .collect();
    edges.sort_unstable();
    a.not_delaunay = edges
        .windows(2)
        .filter(|w| {
            (w[0].0, w[0].1) == (w[1].0, w[1].1) && {
                let [x, y, z] = tri[w[0].2 as usize].0.map(|i| p[i as usize]);
                side(x, y, z, p[w[1].3 as usize]) > 0.0
            }
        })
        .count();
    a
}

fn unit32(p: [f64; 3]) -> [f32; 3] {
    let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    p.map(|x| (x / l) as f32)
}

/// Deterministic points in the unit ball, projected to the sphere.
fn random(n: usize, mut s: u64) -> Vec<[f32; 3]> {
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as f64 / (1u64 << 30) as f64 - 1.0
    };
    let mut out = Vec::new();
    while out.len() < n {
        let p = [next(), next(), next()];
        let l = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        if l < 1.0 && l > 1e-3 {
            out.push(unit32(p));
        }
    }
    out
}

fn build(sites: &[[f32; 3]]) -> Result<Diagram, Error> {
    compute(&mut Workspace::default(), sites, Options::default())
}

fn same(a: &Diagram, b: &Diagram) {
    assert_eq!(a.vertices, b.vertices);
    assert_eq!(a.cells, b.cells);
    assert_eq!(a.indices, b.indices);
}

fn check(sites: &[[f32; 3]]) {
    let d = build(sites).unwrap();
    let a = audit(sites, &d.vertices, |i| {
        let (s, l) = d.cells[i];
        d.indices[s as usize..(s + l) as usize].to_vec()
    });
    assert_eq!(a.vertices, 2 * sites.len() - 4);
    assert_eq!(
        (a.irregular, a.broken_edges, a.not_delaunay),
        (0, 0, 0),
        "{a:?}"
    );
    assert!(a.max_vertex_error < 1e-7, "{a:?}");
}

/// Subdivided cube faces: every quad is exactly or nearly cocircular, across
/// face seams and tile boundaries.
fn cube_grid(k: i32) -> Vec<[f32; 3]> {
    let mut v = Vec::new();
    for x in -k..=k {
        for y in -k..=k {
            for z in -k..=k {
                if x.abs().max(y.abs()).max(z.abs()) == k {
                    v.push(unit32([x as f64, y as f64, z as f64]));
                }
            }
        }
    }
    v
}

#[test]
fn random_sites_single_and_tiled() {
    for n in [4 + 20, 500, 19_999, 20_000, 150_000] {
        check(&random(n, n as u64));
    }
}

#[test]
fn cocircular_grids_agree_across_tiles() {
    for k in [1, 2, 10, 40, 80] {
        check(&cube_grid(k));
    }
}

#[test]
fn strong_density_contrast() {
    for scale in [1e-1, 1e-2, 1e-3] {
        let mut v = random(20_000, 7);
        for p in random(80_000, 8) {
            v.push(unit32([p[0] as f64 * scale, p[1] as f64 * scale, 1.0]));
        }
        v.sort_by_key(|p| p.map(f32::to_bits));
        v.dedup();
        check(&v);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn output_does_not_depend_on_thread_count() {
    let sites = random(60_000, 3);
    let run = |t| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap();
        pool.install(|| build(&sites).unwrap())
    };
    let (a, b) = (run(1), run(7));
    same(&a, &b);
}

/// Sizes go up and down, with failures in between.
#[test]
fn reused_storage_gives_the_same_diagram() {
    let mut space = Workspace::default();
    for n in [60_000, 500, 100_000, 24, 20_000] {
        let sites = random(n, n as u64);
        let fresh = build(&sites).unwrap();
        let d = compute(&mut space, &sites, Options::default()).unwrap();
        same(&d, &fresh);
        let mut bad = random(50_000, 1);
        bad[49_999] = bad[0];
        assert_eq!(
            compute(&mut space, &bad, Options::default()).err(),
            Some(Error::Coincident)
        );
        bad[7][0] = f32::NAN;
        assert_eq!(
            compute(&mut space, &bad, Options::default()).err(),
            Some(Error::NotUnit)
        );
    }
}

#[test]
fn unsupported_inputs_are_errors() {
    assert_eq!(build(&random(3, 1)).err(), Some(Error::TooFew));
    let circle: Vec<_> = (0..40)
        .map(|i| (i as f64 * 0.15).sin_cos())
        .map(|(s, c)| [s as f32, c as f32, 0.0])
        .collect();
    assert_eq!(build(&circle).err(), Some(Error::Coplanar));
}

/// Sites that do not surround the origin leave cells wider than a hemisphere.
#[test]
fn hemispheres_and_caps() {
    for n in [60, 50_000] {
        for z in [0.0, 0.1, 0.9] {
            let cap: Vec<_> = random(n, 5)
                .into_iter()
                .map(|p| unit32([p[0] as f64, p[1] as f64, p[2].abs() as f64 + 3.0 * z]))
                .collect();
            let mut cap = cap;
            cap.sort_by_key(|p| p.map(f32::to_bits));
            cap.dedup();
            check(&cap);
        }
    }
}

/// Many sites exactly on a great circle with one side empty. The facets between
/// them lie in a plane through the origin, where radial tie-breaking decides
/// nothing, a walk has no direction, and all of them share one empty cap.
#[test]
fn rims_of_hemispheres_agree_across_tiles() {
    let circle = |n: usize, z: f64| {
        (0..n).map(move |i| {
            let (s, c) = (i as f64 / n as f64 * std::f64::consts::TAU).sin_cos();
            let r = (1.0 - z * z).sqrt();
            [r * c, r * s, z]
        })
    };
    let pole = [[0.0, 0.0, 1.0]];
    let ring: Vec<D3> = circle(20_000, 0.0).chain(pole).collect();
    let grid: Vec<D3> = (0..100)
        .flat_map(|j| circle(200, (j as f64 / 200.0 * std::f64::consts::PI).sin()))
        .chain(pole)
        .collect();
    let inside = random(14_000, 9)
        .into_iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2].abs() as f64]);
    let cloud: Vec<D3> = circle(6_000, 0.0).chain(inside).collect();
    let half = 0.5f64.sqrt();
    // Into the planes z = 0, x = 0 and x = y, which f32 can represent.
    let turns: [fn(D3, f64) -> D3; 3] = [
        |p, _| p,
        |p, _| [-p[2], p[0], p[1]],
        |p, h| [h * p[0] + p[2], h * p[0] - p[2], p[1]],
    ];
    for sites in [ring, grid, cloud] {
        for turn in turns {
            let sites: Vec<_> = sites.iter().map(|&p| unit32(turn(p, half))).collect();
            check(&sites);
        }
    }
}

/// Pairs, triples and chains near each other, across leaves and cube faces.
fn clumped(n: usize, gap: f64) -> Vec<[f32; 3]> {
    let mut v = random(n, 11);
    for (k, p) in random(n, 12).into_iter().enumerate() {
        let near = v[k * 7 % v.len()];
        v.push(unit32(std::array::from_fn(|i| {
            near[i] as f64 + gap * p[i] as f64
        })));
    }
    v
}

#[test]
fn close_pairs_match_brute_force() {
    let distance = |a: [f32; 3], b: [f32; 3]| {
        let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    };
    for (threshold, n) in [(1.4e-6f32, 1500), (1e-3, 1500), (0.3, 300), (1.99, 60)] {
        let sites = clumped(n, threshold as f64);
        let mut index = Index::default();
        index.rebuild(&sites, &mut Vec::new()).unwrap();
        let mut pairs = index.close_pairs(&sites, threshold, usize::MAX).unwrap();
        pairs
            .iter_mut()
            .for_each(|p| *p = (p.0.min(p.1), p.0.max(p.1)));
        pairs.sort_unstable();
        let mut expected = Vec::new();
        for i in 0..sites.len() {
            for j in i + 1..sites.len() {
                if distance(sites[i], sites[j]) < threshold * threshold {
                    expected.push((i as u32, j as u32));
                }
            }
        }
        assert!(!expected.is_empty());
        assert_eq!(pairs, expected, "threshold {threshold}");
        let count = expected.len();
        assert!(index.close_pairs(&sites, threshold, count).is_some());
        assert!(index.close_pairs(&sites, threshold, count - 1).is_none());
    }
}

#[test]
fn merging_equals_building_what_is_left() {
    for n in [300, 40_000, 150_000] {
        let sites = clumped(n, 1e-6);
        let mut left = Vec::new();
        let mut resolve = |pairs: &[(u32, u32)]| {
            let mut dropped: Vec<u32> = pairs.iter().map(|&(a, b)| a.max(b)).collect();
            dropped.sort_unstable();
            dropped.dedup();
            let kept = |i: &usize| dropped.binary_search(&(*i as u32)).is_err();
            left.extend((0..sites.len()).filter(kept).map(|i| sites[i]));
            dropped
        };
        let options = Options {
            merge: Some(Merge {
                threshold: 1.4e-6,
                max_pairs: usize::MAX,
                resolve: &mut resolve,
            }),
            ..Options::default()
        };
        let merged = compute(&mut Workspace::default(), &sites, options).unwrap();
        assert!(left.len() < sites.len());
        same(&merged, &build(&left).unwrap());
    }
}

#[test]
fn corners_and_short_edges_are_complete() {
    let sites = clumped(20_000, 1e-3);
    for short in [0.0, 1e-3] {
        let options = Options {
            short,
            corners: true,
            ..Options::default()
        };
        let d = compute(&mut Workspace::default(), &sites, options).unwrap();
        let mut around = vec![Vec::new(); d.vertices.len()];
        let mut expected = Vec::new();
        let cell = |i: usize| {
            let (s, l) = d.cells[i];
            &d.indices[s as usize..(s + l) as usize]
        };
        for i in 0..sites.len() {
            cell(i)
                .iter()
                .for_each(|&v| around[v as usize].push(i as u32));
        }
        for (around, corners) in around.iter().zip(&d.corners) {
            let mut corners = *corners;
            corners.sort_unstable();
            assert_eq!(around[..], corners);
        }
        for i in 0..sites.len() {
            let c = cell(i);
            for k in 0..c.len() {
                let (a, b) = (c[k] as usize, c[(k + 1) % c.len()] as usize);
                let (p, q) = (d.vertices[a], d.vertices[b]);
                let square: f32 = (0..3).map(|k| (p[k] - q[k]).powi(2)).sum();
                if square.sqrt() <= short {
                    expected.extend(d.corners[a].iter().chain(&d.corners[b]));
                }
            }
        }
        assert!(short == 0.0 || !expected.is_empty());
        for cell in expected {
            assert!(d.short.binary_search(cell).is_ok());
        }
    }
}
