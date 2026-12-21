use bench_tiled_delaunay::{triangulate, verify::audit};

fn random(n: usize, mut s: u64) -> Vec<[f64; 2]> {
    let mut next = || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n).map(|_| [next(), next()]).collect()
}

fn check(p: &[[f64; 2]]) {
    let t = triangulate(p).unwrap();
    audit(p, &t).unwrap();
}

#[test]
fn random_points_single_and_tiled() {
    for n in [3, 4, 5, 50, 19_999, 20_000, 200_000] {
        check(&random(n, n as u64));
    }
}

#[test]
fn exact_grids_have_collinear_hulls_and_cocircular_cells() {
    for (w, h) in [(2, 2), (3, 7), (2, 30_000), (300, 300), (1000, 60)] {
        let p: Vec<_> = (0..w * h)
            .map(|i| [(i % w) as f64, (i / w) as f64])
            .collect();
        check(&p);
    }
}

#[test]
fn points_on_a_circle_and_on_two_lines() {
    let ring = |n: usize| (0..n).map(move |i| i as f64 / n as f64 * std::f64::consts::TAU);
    check(&ring(20_500).map(|t| [t.cos(), t.sin()]).collect::<Vec<_>>());
    let mut p: Vec<_> = (0..25_000).map(|i| [i as f64, 0.0]).collect();
    p.push([12_000.5, 1.0]);
    check(&p);
}

#[test]
fn density_contrast_and_offset_coordinates() {
    for scale in [1e-2, 1e-4, 1e-7] {
        let mut p = random(20_000, 1);
        p.extend(
            random(60_000, 2)
                .iter()
                .map(|q| [0.3 + scale * q[0], 0.7 + scale * q[1]]),
        );
        p.sort_by(|a, b| a.partial_cmp(b).unwrap());
        p.dedup();
        check(&p);
    }
    check(
        &random(60_000, 3)
            .iter()
            .map(|q| [1e6 + q[0], -3e6 + q[1]])
            .collect::<Vec<_>>(),
    );
}

#[test]
fn output_does_not_depend_on_thread_count() {
    let p = random(80_000, 9);
    let run = |t| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap();
        pool.install(|| triangulate(&p).unwrap())
    };
    let (a, b) = (run(1), run(7));
    assert_eq!(a.triangles, b.triangles);
    assert_eq!(a.adjacent, b.adjacent);
}

#[test]
fn unsupported_inputs_are_errors() {
    for n in [100, 50_000] {
        let mut p = random(n, 4);
        p[n - 1] = p[0];
        assert!(triangulate(&p).is_err());
        p[n - 1] = [f64::NAN, 0.0];
        assert!(triangulate(&p).is_err());
        assert!(triangulate(&(0..n).map(|i| [i as f64, i as f64]).collect::<Vec<_>>()).is_err());
    }
    assert!(triangulate(&[[0.0, 0.0], [1.0, 0.0]]).is_err());
}
