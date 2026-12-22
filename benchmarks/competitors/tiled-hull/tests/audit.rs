use bench_tiled_hull::{compute, verify::audit, Diagram, Workspace};

fn unit(p: [f64; 3]) -> [f32; 3] {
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
            out.push(unit(p));
        }
    }
    out
}

fn check(sites: &[[f32; 3]]) -> Diagram {
    let d = compute(sites).unwrap();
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
    d
}

/// Subdivided cube faces: every quad is exactly or nearly cocircular, across
/// face seams and tile boundaries.
fn cube_grid(k: i32) -> Vec<[f32; 3]> {
    let mut v = Vec::new();
    for x in -k..=k {
        for y in -k..=k {
            for z in -k..=k {
                if x.abs().max(y.abs()).max(z.abs()) == k {
                    v.push(unit([x as f64, y as f64, z as f64]));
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
            v.push(unit([p[0] as f64 * scale, p[1] as f64 * scale, 1.0]));
        }
        v.sort_by_key(|p| p.map(f32::to_bits));
        v.dedup();
        check(&v);
    }
}

#[test]
fn output_does_not_depend_on_thread_count() {
    let sites = random(60_000, 3);
    let run = |t| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap();
        pool.install(|| compute(&sites).unwrap())
    };
    let (a, b) = (run(1), run(7));
    assert_eq!(a.vertices, b.vertices);
    assert_eq!(a.cells, b.cells);
    assert_eq!(a.indices, b.indices);
}

/// Sizes go up and down, with failures in between.
#[test]
fn reused_storage_gives_the_same_diagram() {
    let (mut space, mut d) = (Workspace::default(), Diagram::default());
    for n in [60_000, 500, 150_000, 24, 20_000] {
        let sites = random(n, n as u64);
        let fresh = compute(&sites).unwrap();
        space.compute_into(&sites, &mut d).unwrap();
        assert_eq!(d.vertices, fresh.vertices);
        assert_eq!(d.cells, fresh.cells);
        assert_eq!(d.indices, fresh.indices);
        let mut bad = random(50_000, 1);
        bad[49_999] = bad[0];
        assert!(space.compute_into(&bad, &mut d).is_err());
        bad[7][0] = f32::NAN;
        assert!(space.compute_into(&bad, &mut d).is_err());
    }
}

#[test]
fn unsupported_inputs_are_errors() {
    for n in [100, 50_000] {
        let mut dup = random(n, 1);
        dup[n - 1] = dup[0];
        assert!(compute(&dup).is_err());
        let mut nan = random(n, 1);
        nan[3][1] = f32::NAN;
        assert!(compute(&nan).is_err());
        let half: Vec<_> = random(n, 1).into_iter().filter(|p| p[2] > 0.1).collect();
        assert!(compute(&half).is_err());
    }
    assert!(compute(&random(3, 1)).is_err());
}
