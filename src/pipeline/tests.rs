use super::coplanar::{
    classify_exact_affine_circle, classify_near_great_circle, stable_rank2_normal,
};
use super::*;
use crate::VoronoiError;

fn disabled_weld_cell_killing_points() -> Vec<Vec3> {
    fn displaced(mut b: [f64; 3], theta: f64, phi: f64) -> Vec3 {
        let bl = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
        for x in &mut b {
            *x /= bl;
        }
        let el = (b[0] * b[0] + b[1] * b[1]).sqrt();
        let e = [-b[1] / el, b[0] / el, 0.0];
        let f = [
            b[1] * e[2] - b[2] * e[1],
            b[2] * e[0] - b[0] * e[2],
            b[0] * e[1] - b[1] * e[0],
        ];
        let c = theta.cos();
        let s = theta.sin();
        Vec3::new(
            (c * b[0] + s * (phi.cos() * e[0] + phi.sin() * f[0])) as f32,
            (c * b[1] + s * (phi.cos() * e[1] + phi.sin() * f[1])) as f32,
            (c * b[2] + s * (phi.cos() * e[2] + phi.sin() * f[2])) as f32,
        )
        .normalize()
    }

    let base = [-0.61, -0.27, 0.74];
    let theta = 3.0e-8;
    let phase = 0.15;
    let ring = 6;
    let mut points = vec![displaced(base, 0.0, 0.0)];
    for k in 0..ring {
        points.push(displaced(
            base,
            theta,
            phase + std::f64::consts::TAU * k as f64 / ring as f64,
        ));
    }
    let local = points.clone();
    points.extend(local.into_iter().map(|point| -point));
    points
}

#[test]
fn exact_zero_elision_rebuilds_a_strict_compact_mesh() {
    let points = disabled_weld_cell_killing_points();
    let state = run_core_pipeline(
        &mut points.clone(),
        PreprocessMode::Disabled,
        None,
        &mut tiled::Workspace::default(),
    )
    .expect("cell-killing fixture should reach output resolution");
    assert_eq!(state.cell_killing_generators, [5, 12]);
    assert_eq!(state.output_resolution.cell_killing_components_preserved, 2);

    let elision = super::output_resolution::elide_exact_zero_cells_for_mesh(
        &state.points,
        &state.vertices,
        &state.cells,
        &state.cell_indices,
    )
    .expect("global exact-zero elision quotient should be a valid cell mesh");
    assert_eq!(elision.zero_edges_before, 2);
    assert_eq!(elision.zero_components_before, 2);
    assert_eq!(elision.effective_cells_elided, 2);
    assert_eq!(elision.degree_two_vertices_suppressed, 2);
    assert!(
        elision.max_suppression_cross_track_radians.is_finite()
            && elision.max_suppression_cross_track_radians <= 1.0e-6,
        "forced boundary merge moved off its replacement great circle by {:.3e} rad",
        elision.max_suppression_cross_track_radians,
    );
    assert_eq!(elision.diagram.num_cells(), points.len() - 2);
    assert_eq!(elision.effective_to_cell[5], None);
    assert_eq!(elision.effective_to_cell[12], None);
    assert_eq!(
        elision
            .effective_to_cell
            .iter()
            .filter(|cell| cell.is_none())
            .count(),
        2
    );
    assert_eq!(elision.cell_to_effective.len(), elision.diagram.num_cells());
    assert!(elision.diagram.build_adjacency().is_complete());
    let validation = crate::validation::validate(&elision.diagram);
    assert!(validation.is_strictly_valid(), "{}", validation.headline());
    assert_eq!(validation.zero_length_edges, 0);

    let mut welded_points = points.clone();
    welded_points.push(welded_points[5]);
    let welded_state = run_core_pipeline(
        &mut welded_points.clone(),
        PreprocessMode::MergeWithin(1.0e-10),
        None,
        &mut tiled::Workspace::default(),
    )
    .expect("welded extension should reach output resolution");
    let merge = welded_state
        .merge
        .as_ref()
        .expect("duplicate generator should be welded");
    let welded_elision = super::output_resolution::elide_exact_zero_cells_for_mesh(
        &state.points,
        &welded_state.vertices,
        &welded_state.cells,
        &welded_state.cell_indices,
    )
    .expect("welded effective mesh should admit the same quotient");
    let original_to_cell: Vec<Option<u32>> = (0..welded_points.len() as u32)
        .map(|original| welded_elision.effective_to_cell[merge.effective(original) as usize])
        .collect();
    let elided_originals: Vec<usize> = original_to_cell
        .iter()
        .enumerate()
        .filter_map(|(original, cell)| cell.is_none().then_some(original))
        .collect();
    assert_eq!(elided_originals, [5, 12, 14]);
    assert_eq!(welded_elision.diagram.num_cells(), 12);
    assert_eq!(welded_elision.effective_cells_elided, 2);
    assert_eq!(welded_elision.degree_two_vertices_suppressed, 2);
}

#[test]
fn unusable_generators_are_named() {
    let mut points = vec![Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y];
    points[3] = Vec3::splat(9.0);
    let error = compute(points, &VoronoiConfig::default()).unwrap_err();
    assert!(
        matches!(error, VoronoiError::InvalidInput { point_index: 3, .. }),
        "{error:?}"
    );
}

#[test]
fn welding_below_four_generators_reports_what_is_left() {
    let points = vec![Vec3::X, Vec3::Y, Vec3::Z, Vec3::X, Vec3::Y];
    let strict = VoronoiConfig::default().with_degenerate_mode(DegenerateMode::Strict);
    let error = compute(points, &strict).unwrap_err();
    assert!(
        matches!(error, VoronoiError::InsufficientPoints(3)),
        "{error:?}"
    );
}

#[test]
fn fused_validation_reports_non_finite_at_start_middle_and_end() {
    let invalids = [
        (0usize, Vec3::new(f32::NAN, 2.0, 3.0)),
        (2usize, Vec3::new(1.0, f32::INFINITY, 3.0)),
        (4usize, Vec3::new(1.0, 2.0, f32::NEG_INFINITY)),
    ];

    for (bad_idx, bad) in invalids {
        let mut points = vec![Vec3::new(0.5, 0.5, 0.5); 5];
        points[bad_idx] = bad;
        let err = validate_and_canonicalize_unit_points(&mut points)
            .expect_err("non-finite generator must be rejected");
        match err {
            VoronoiError::InvalidInput {
                point_index,
                message,
            } => {
                assert_eq!(point_index, bad_idx);
                assert_eq!(
                    message,
                    format!(
                        "point has a non-finite component: ({}, {}, {})",
                        bad.x, bad.y, bad.z
                    )
                );
                assert_eq!(
                    points[bad_idx].to_array().map(f32::to_bits),
                    bad.to_array().map(f32::to_bits)
                );
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }
}

#[test]
fn fused_validation_chooses_first_invalid_across_parallel_chunks() {
    const CHUNK: usize = 1 << 16;
    let first_bad = CHUNK + 7;
    let mut points = vec![Vec3::new(0.5, 0.5, 0.5); 2 * CHUNK + 3];
    points[first_bad] = Vec3::new(1.0, f32::NAN, 3.0);
    points[2 * CHUNK + 1] = Vec3::new(f32::INFINITY, 2.0, 3.0);

    let err = validate_and_canonicalize_unit_points(&mut points)
        .expect_err("non-finite generators must be rejected");
    assert!(matches!(
        err,
        VoronoiError::InvalidInput {
            point_index,
            ..
        } if point_index == first_bad
    ));
}

#[test]
fn fused_validation_preserves_canonicalization_bits() {
    let mut points = vec![
        Vec3::new(0.3, -0.7, 0.2),
        Vec3::new(-0.4, 0.6, 0.8),
        Vec3::new(3.0, 0.0, 0.0),
    ];
    let expected: Vec<Vec3> = points
        .iter()
        .map(|p| {
            let v = glam::DVec3::new(p.x as f64, p.y as f64, p.z as f64);
            let len_sq = v.length_squared();
            if (0.25..=4.0).contains(&len_sq) {
                let n = v / len_sq.sqrt();
                Vec3::new(n.x as f32, n.y as f32, n.z as f32)
            } else {
                *p
            }
        })
        .collect();

    validate_and_canonicalize_unit_points(&mut points).expect("finite points must pass");
    for (got, expected) in points.iter().zip(&expected) {
        assert_eq!(
            got.to_array().map(f32::to_bits),
            expected.to_array().map(f32::to_bits)
        );
    }
}

#[test]
fn stable_rank2_normal_repivots_for_two_arc_ordering() {
    let points: Vec<Vec3> = [0.0f32, 20.0, 160.0, 180.0, 200.0, 340.0]
        .into_iter()
        .map(|degrees| {
            let angle = degrees.to_radians();
            Vec3::new(angle.cos(), angle.sin(), 0.0)
        })
        .collect();

    // No pair involving the first point clears the stability threshold:
    // the second sweep must re-pivot onto an arc endpoint.
    let first = points[0];
    assert!(
        points
            .iter()
            .map(|&p| first.cross(p).length_squared())
            .fold(0.0f32, f32::max)
            < 0.25
    );
    let normal = stable_rank2_normal(&points).expect("stable pair should be found");
    assert!(normal.z.abs() > 0.999_999);
}

#[test]
fn stable_rank2_normal_large_nonplanar_probe_is_linear() {
    // Large enough that the former all-pairs implementation is
    // impractical even as a unit test. The candidate plane is rejected by
    // the caller's all-point plane check; this test pins bounded pair
    // selection itself.
    let points: Vec<Vec3> = (0..100_000)
        .map(|i| match i % 3 {
            0 => Vec3::X,
            1 => Vec3::Y,
            _ => Vec3::Z,
        })
        .collect();
    assert!(stable_rank2_normal(&points).is_some());
    assert!(classify_near_great_circle(&points).is_none());
}

#[test]
fn rank2_classifier_scales_to_large_great_circle() {
    let n = 100_000usize;
    let points: Vec<Vec3> = (0..n)
        .map(|i| {
            let angle = std::f32::consts::TAU * i as f32 / n as f32;
            Vec3::new(angle.cos(), angle.sin(), 0.0)
        })
        .collect();
    let class = classify_near_great_circle(&points)
        .expect("full great-circle fixture should be classified as rank 2");
    assert!(class.normal.z.abs() > 0.999_999);
}

#[test]
fn exact_affine_circle_classifier_uses_exact_canonical_model() {
    let coplanar = [
        Vec3::new(0.8, 0.0, 0.6),
        Vec3::new(0.0, 0.8, 0.6),
        Vec3::new(-0.8, 0.0, 0.6),
        Vec3::new(0.0, -0.8, 0.6),
    ];
    let class = classify_exact_affine_circle(&coplanar)
        .expect("constant-z canonical points are exactly affinely coplanar");
    assert!(class.normal.z.abs() > 0.999_999);

    let mut noncoplanar = coplanar;
    noncoplanar[3].z = f32::from_bits(noncoplanar[3].z.to_bits() + 1);
    assert!(
        classify_exact_affine_circle(&noncoplanar).is_none(),
        "one f32 ulp off the plane must not tolerance-classify as exact"
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn reject_generator_counts_above_u32_capacity() {
    let err = validate_generator_capacity((u32::MAX as usize) + 1)
        .expect_err("generator count above u32::MAX should fail");
    match err {
        VoronoiError::RepresentationLimit(msg) => {
            assert!(msg.contains("generator count"));
            assert!(msg.contains("u32"));
        }
        other => panic!("expected RepresentationLimit, got {:?}", other),
    }
}

/// Three distinct points and a repeat are coplanar, which the default handles
/// by moving all four slightly off their plane.
#[test]
fn three_points_and_a_repeat_are_perturbed() {
    let points = [
        [1.0f32, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ];
    let output = crate::compute_with_report(&points, VoronoiConfig::default()).unwrap();
    assert!(output.report.degenerate.perturbation_applied);
    assert!(output.report.validation.is_strictly_valid());
    assert!(matches!(
        crate::compute(&points[..3]),
        Err(VoronoiError::InsufficientPoints(3))
    ));
}

/// Near a zero coordinate f32 separates points that f64 cannot place convexly
/// on the sphere. Without welding they are an error or a valid diagram.
#[test]
fn unwelded_clusters_never_panic() {
    let config = VoronoiConfig::default().with_preprocess_mode(PreprocessMode::Disabled);
    let mut state = 1u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0) as f32
    };
    let (mut valid, mut refused) = (0, 0);
    for case in 0..2_000 {
        let radius = 10f32.powi(-(case % 7) - 5);
        let mut points: Vec<Vec3> = (0..20)
            .map(|_| Vec3::new(next(), next(), next()).normalize())
            .collect();
        points.extend((0..3 + case % 11).map(|_| Vec3::new(next() * radius, next() * radius, 1.0)));
        match crate::pipeline::compute_with_report(points, &config) {
            Ok(output) => {
                assert!(output.report.validation.is_strictly_valid(), "{case}");
                valid += 1;
            }
            Err(VoronoiError::DegenerateInput { .. }) => refused += 1,
            Err(error) => panic!("case {case}: {error}"),
        }
    }
    assert!(valid > 500 && refused > 100, "{valid} {refused}");
}

/// Welding leaves points on one circle, which are then moved off it.
#[test]
fn rings_with_repeated_points_are_welded_and_perturbed() {
    for (n, offset) in [(6, 0.0), (100, 0.0), (101, 1e-7), (1000, 0.0)] {
        let mut points: Vec<Vec3> = (0..n)
            .map(|i| {
                let a = i as f32 / n as f32 * std::f32::consts::TAU;
                Vec3::new(a.cos(), a.sin(), 0.0)
            })
            .collect();
        let near = points[1] + Vec3::new(offset, 0.0, 0.0);
        points.insert(4, near.normalize());
        let output = compute_with_report(points.clone(), &VoronoiConfig::default()).unwrap();
        assert!(output.report.validation.is_strictly_valid(), "{n}");
        assert!(output.report.degenerate.perturbation_applied);
        assert_eq!(output.report.preprocess.num_merged, 1, "{n}");
        assert_eq!(output.diagram.canonical_cell_index(4), 1);
        let unwelded = VoronoiConfig::default().with_preprocess_mode(PreprocessMode::Disabled);
        if offset == 0.0 {
            let error = compute(points, &unwelded).unwrap_err();
            assert!(matches!(error, VoronoiError::DegenerateInput { .. }));
        }
    }
}
