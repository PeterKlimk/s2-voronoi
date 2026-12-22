//! Strongly concentrated inputs, which need tiles of very different extent.

mod support;

use support::points::{bimodal_density_points, clustered_cap_points, mega_points, TestPoint};
use voronoi_mesh::{compute, compute_with_report, VoronoiConfig, VoronoiWorkspace};

fn check(name: &str, points: &[TestPoint]) {
    let report = compute_with_report(points, VoronoiConfig::default())
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .report;
    assert!(
        report.validation.is_strictly_valid(),
        "{name}: {}",
        report.validation.headline()
    );
    assert_eq!(
        report
            .validation
            .cells_with_fewer_than_three_stored_positions,
        0,
        "{name}"
    );
}

#[test]
fn concentrated_inputs_are_strictly_valid() {
    for seed in [1, 2, 15] {
        check("mega", &mega_points(100_000, 0.8, seed));
        check("clustered", &clustered_cap_points(100_000, 0.15, seed));
        check("bimodal", &bimodal_density_points(100_000, 0.1, seed));
    }
}

#[test]
#[ignore = "larger sweep; run with --ignored"]
fn concentrated_sweep() {
    for seed in 1..=10 {
        check("mega", &mega_points(500_000, 0.8, seed));
    }
}

/// A workspace, or another number of threads, changes nothing.
#[test]
fn output_is_reproducible() {
    let mut workspace = VoronoiWorkspace::new();
    for n in [50_000, 90_000, 200, 60_000] {
        let points = mega_points(n, 0.8, 2);
        let expected = compute(&points).unwrap();
        let reused = workspace.compute(&points).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        for other in [reused, pool.install(|| compute(&points).unwrap())] {
            assert_eq!(other.vertices(), expected.vertices());
            for (a, b) in other.iter_cells().zip(expected.iter_cells()) {
                assert_eq!(a.vertex_indices, b.vertex_indices);
            }
        }
    }
}
