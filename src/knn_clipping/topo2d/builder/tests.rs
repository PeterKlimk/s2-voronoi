use super::projection::MIN_PROJECTION_COS;
use super::*;
use crate::knn_clipping::topo2d::types::{ClipResult, HalfPlane};
use crate::live_dedup::CellOutputBuffer;
use glam::Vec3;
use std::cmp::Ordering;

fn generic_sphere_points(n: usize) -> Vec<Vec3> {
    let golden_angle = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    (0..n)
        .map(|i| {
            let y = 1.0 - (2.0 * i as f32 + 1.0) / n as f32;
            let radius = (1.0 - y * y).sqrt();
            let theta = golden_angle * i as f32;
            let jitter_x = (((i * 37 + 11) as f32) * 0.12345).sin() * 0.002;
            let jitter_z = (((i * 53 + 7) as f32) * 0.23456).cos() * 0.002;
            let x = radius * theta.cos() + jitter_x;
            let z = radius * theta.sin() + jitter_z;
            Vec3::new(x, y, z).normalize()
        })
        .collect()
}

fn clip_all_neighbors(builder: &mut Topo2DBuilder, points: &[Vec3], i: usize) {
    let mut neighbors: Vec<usize> = (0..points.len()).filter(|&j| j != i).collect();
    neighbors.sort_by(|&a, &b| {
        points[i]
            .dot(points[b])
            .partial_cmp(&points[i].dot(points[a]))
            .unwrap_or(Ordering::Equal)
    });

    for &j in &neighbors {
        let result = builder.clip_with_slot_result(j, j as u32, points[j]);
        assert!(
            result.is_ok(),
            "cell {} clipping against neighbor {} failed with {:?}",
            i,
            j,
            result
        );
    }
}

fn fallback_points(g: Vec3, h1: Vec3, h2: Vec3, h3: Vec3) -> Vec<Vec3> {
    let mut points = vec![Vec3::ZERO; 14];
    points[0] = g;
    points[11] = h1;
    points[12] = h2;
    points[13] = h3;
    points
}

fn fallback_points4(g: Vec3, h1: Vec3, h2: Vec3, h3: Vec3, h4: Vec3) -> Vec<Vec3> {
    let mut points = fallback_points(g, h1, h2, h3);
    points.resize(15, Vec3::ZERO);
    points[14] = h4;
    points
}

fn install_bounded_radius(builder: &mut Topo2DBuilder, max_r2: f64) {
    let gnomonic = builder.as_gnomonic_mut();
    gnomonic.poly_a.clear();
    gnomonic.poly_a.len = 3;
    gnomonic.poly_a.has_bounding_ref = false;
    gnomonic.poly_a.max_r2 = max_r2;
    gnomonic.use_a = true;
    gnomonic.term_cache_valid = false;
}

fn termination_formula(gnomonic: &GnomonicBuilder, max_r2: f64) -> f64 {
    let tan2 = max_r2 * gnomonic.chart_metric_r2_scale;
    let sin_theta = (tan2 / (1.0 + tan2)).sqrt();
    let chord = 2.0 * (sin_theta + crate::tolerances::TERMINATION_ANGLE_PAD);
    chord * chord * (1.0 + crate::tolerances::TERMINATION_RELATIVE_GUARD)
}

fn max_r2_for_theta(gnomonic: &GnomonicBuilder, theta: f64) -> f64 {
    theta.tan().powi(2) / gnomonic.chart_metric_r2_scale
}

#[test]
fn cached_termination_threshold_is_strict_across_cell_scales() {
    // Includes cells whose 1 - cos is far below f32::EPSILON.
    for theta in [1.0e-6, 1.0e-4, 0.20, std::f64::consts::FRAC_PI_4, 1.00] {
        let mut builder = Topo2DBuilder::new(0, Vec3::Z);
        let max_r2 = max_r2_for_theta(builder.as_gnomonic(), theta);
        install_bounded_radius(&mut builder, max_r2);

        assert!(!builder.can_terminate(0.0));
        let expected = termination_formula(builder.as_gnomonic(), max_r2);
        let cache = builder.as_gnomonic().term_threshold_cache;
        assert_eq!(cache.to_bits(), expected.to_bits(), "{theta} cache formula");
        let ideal = (2.0 * theta.sin()).powi(2);
        assert!(cache > ideal, "{theta}: conservative");
        assert!(
            cache
                < ideal * (1.0 + 1.0e-5)
                    + 16.0 * theta * crate::tolerances::TERMINATION_ANGLE_PAD
                    + 1.0e-11,
            "{theta}: tight"
        );

        // Isolate the strict comparison at representable neighbors.
        let pivot = cache as f32;
        builder.as_gnomonic_mut().term_threshold_cache = pivot as f64;
        assert!(builder.can_terminate(pivot.next_up()), "{theta}: next_up");
        assert!(builder.can_terminate(pivot.next_up()), "{theta}: repeat");
        assert!(!builder.can_terminate(pivot), "{theta}: equality");
        assert!(
            !builder.can_terminate(pivot.next_down()),
            "{theta}: next_down"
        );
    }
}

fn canonical_norm_extrema() -> (Vec3, Vec3) {
    let mut state = 0x8a5c_d789_635d_2dff_u64;
    let mut min = (f64::INFINITY, Vec3::ZERO);
    let mut max = (f64::NEG_INFINITY, Vec3::ZERO);
    for _ in 0..50_000 {
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as i64) as f64
        };
        let raw = glam::DVec3::new(sample(), sample(), sample());
        let unit = raw.normalize();
        let canonical = Vec3::new(unit.x as f32, unit.y as f32, unit.z as f32);
        let promoted = glam::DVec3::new(canonical.x as f64, canonical.y as f64, canonical.z as f64);
        let norm = promoted.length();
        if norm < min.0 {
            min = (norm, canonical);
        }
        if norm > max.0 {
            max = (norm, canonical);
        }
    }
    (min.1, max.1)
}

/// The ranked raw f32 squared chord may exceed the ideal unit chord only by
/// less than the termination guard, at every separation scale and for
/// generators at both ends of the canonical norm envelope.
#[test]
fn raw_squared_chord_error_stays_inside_termination_guard() {
    let (min_norm_point, max_norm_point) = canonical_norm_extrema();
    let slack = crate::tolerances::CANONICAL_UNIT_NORM_SLACK;
    for g in [min_norm_point, max_norm_point] {
        assert!((g.as_dvec3().length() - 1.0).abs() <= slack);
        assert!((g.as_dvec3().length() - 1.0).abs() > 0.25 * slack);
        let gd = g.as_dvec3().normalize();
        let axis = gd.any_orthonormal_vector();
        let axis2 = gd.cross(axis);
        for exponent in 1..=20 {
            let gamma = 2.0f64.powi(-exponent);
            for step in 0..64 {
                let (s, c) = (step as f64 * 0.1).sin_cos();
                let dir = axis * c + axis2 * s;
                let h = canonicalize_test_candidate(gd * gamma.cos() + dir * gamma.sin());
                let raw = crate::fp::dist_sq3_f32(g.x, g.y, g.z, h.x, h.y, h.z) as f64;
                // Exact-point angle, not the requested one: rounding `h`
                // moves the site itself.
                let ideal = gd.cross(h.as_dvec3().normalize()).length().powi(2);
                let chord = 2.0 * (1.0 - (1.0 - ideal).max(0.0).sqrt());
                let guarded = (chord.sqrt() + 2.0 * crate::tolerances::TERMINATION_ANGLE_PAD)
                    .powi(2)
                    * (1.0 + crate::tolerances::TERMINATION_RELATIVE_GUARD);
                assert!(
                    raw <= guarded,
                    "gamma=2^-{exponent}: raw={raw} guarded={guarded}"
                );
            }
        }
    }
}

#[test]
fn changed_clip_invalidates_cached_termination_threshold() {
    let mut builder = Topo2DBuilder::new(0, Vec3::Z);
    install_bounded_radius(&mut builder, 0.1);
    assert!(!builder.can_terminate(0.0));
    let old = builder.as_gnomonic().term_threshold_cache;
    assert!(builder.as_gnomonic().term_cache_valid);

    // commit_clip(Changed) consumes the already-written alternate buffer.
    let gnomonic = builder.as_gnomonic_mut();
    gnomonic.poly_b.clear();
    gnomonic.poly_b.len = 3;
    gnomonic.poly_b.has_bounding_ref = false;
    gnomonic.poly_b.max_r2 = 0.4;
    assert_eq!(
        gnomonic.commit_clip(ClipResult::Changed, 1, u32::MAX),
        Ok(ClipResult::Changed)
    );
    assert!(!gnomonic.term_cache_valid);

    assert!(!builder.can_terminate(0.0));
    let new = builder.as_gnomonic().term_threshold_cache;
    assert_ne!(new.to_bits(), old.to_bits());
    assert_eq!(
        new.to_bits(),
        termination_formula(builder.as_gnomonic(), 0.4).to_bits()
    );
}

#[test]
fn changed_clip_fails_when_bounded_polygon_reaches_projection_limit() {
    let mut builder = Topo2DBuilder::new(0, Vec3::Z);
    let gnomonic = builder.as_gnomonic_mut();
    gnomonic.poly_b.clear();
    gnomonic.poly_b.len = 3;
    gnomonic.poly_b.has_bounding_ref = false;
    let invalid_min_cos = MIN_PROJECTION_COS * 0.5;
    gnomonic.poly_b.max_r2 = (1.0 / (invalid_min_cos * invalid_min_cos)) - 1.0;

    let err = builder
        .as_gnomonic_mut()
        .commit_clip(ClipResult::Changed, 1, u32::MAX)
        .expect_err("expected projection-invalid bounded cell to fail");
    assert_eq!(err, crate::live_dedup::CellFailure::ProjectionInvalid);
    assert_eq!(
        builder.failure(),
        Some(crate::live_dedup::CellFailure::ProjectionInvalid)
    );
}

#[test]
fn squared_projection_limit_matches_legacy_boundary() {
    let limit = 1_099_511_627_776.0_f64;
    assert_eq!(MIN_PROJECTION_COS, 2.0_f64.powi(-20));
    for bits in (limit.to_bits() - 4)..=(limit.to_bits() + 4) {
        let metric = f64::from_bits(bits);
        let legacy = metric.sqrt().recip() <= MIN_PROJECTION_COS;
        assert_eq!(
            GnomonicBuilder::projection_metric_exceeds_limit(metric),
            legacy,
            "projection boundary mismatch at {metric:?}"
        );
    }
}

#[test]
fn changed_clip_allows_bounded_polygon_inside_projection_limit() {
    let mut builder = Topo2DBuilder::new(0, Vec3::Z);
    let gnomonic = builder.as_gnomonic_mut();
    gnomonic.poly_b.clear();
    gnomonic.poly_b.len = 3;
    gnomonic.poly_b.has_bounding_ref = false;
    let valid_min_cos = MIN_PROJECTION_COS * 2.0;
    gnomonic.poly_b.max_r2 = (1.0 / (valid_min_cos * valid_min_cos)) - 1.0;

    let result = builder
        .as_gnomonic_mut()
        .commit_clip(ClipResult::Changed, 1, u32::MAX);
    assert_eq!(result, Ok(ClipResult::Changed));
    assert_eq!(builder.failure(), None);
}

#[test]
fn unchanged_clip_skips_projection_validation() {
    let mut builder = Topo2DBuilder::new(0, Vec3::Z);
    let gnomonic = builder.as_gnomonic_mut();
    gnomonic.poly_a.clear();
    gnomonic.poly_a.len = 3;
    gnomonic.poly_a.has_bounding_ref = false;
    gnomonic.poly_a.max_r2 = f64::INFINITY;

    let result = gnomonic.commit_clip(ClipResult::Unchanged, 1, u32::MAX);

    assert_eq!(result, Ok(ClipResult::Unchanged));
    assert_eq!(gnomonic.constraints.len(), 0);
    assert_eq!(builder.failure(), None);
}

#[test]
fn generic_full_sphere_cells_do_not_clip_away() {
    let points = generic_sphere_points(24);

    for i in 0..points.len() {
        let mut builder = Topo2DBuilder::new(i, points[i]);
        clip_all_neighbors(&mut builder, &points, i);
        assert!(
            builder.is_bounded(),
            "cell {} should be bounded after clipping against all neighbors",
            i
        );
        assert_eq!(
            builder.failure(),
            None,
            "cell {} should not fail after clipping against all neighbors",
            i
        );
    }
}

#[test]
fn valid_bounded_cells_reconstruct_vertices_with_healthy_norm() {
    let points = generic_sphere_points(24);

    for i in 0..points.len() {
        let mut builder = Topo2DBuilder::new(i, points[i]);
        clip_all_neighbors(&mut builder, &points, i);
        assert!(builder.is_bounded(), "cell {} should be bounded", i);

        let poly = builder.as_gnomonic().current_poly();
        let basis = &builder.as_gnomonic().basis;
        for v in 0..poly.len {
            let u = poly.us[v];
            let w = poly.vs[v];
            let dir = basis.g + basis.t1 * u + basis.t2 * w;
            let len2 = dir.length_squared();
            assert!(
                len2.is_finite() && len2 > 0.5,
                "cell {} vertex {} reconstructed direction has suspicious len2={}",
                i,
                v,
                len2
            );
        }

        let mut buffer = CellOutputBuffer::default();
        builder
            .to_vertex_data_full(&mut buffer)
            .expect("valid bounded cell should extract vertex data");
        assert!(
            !buffer.vertices.is_empty(),
            "cell {} should produce at least one vertex",
            i
        );
    }
}

#[test]
fn extraction_preserves_large_generator_ids_and_edge_slots() {
    let generator = u32::MAX - 5;
    let neighbors = [u32::MAX - 3, u32::MAX - 2, u32::MAX - 1];
    let slots = [65_537, 90_001, 123_456];
    let directions = [
        Vec3::new(0.25, 0.0, 1.0).normalize(),
        Vec3::new(-0.125, 0.2165, 1.0).normalize(),
        Vec3::new(-0.125, -0.2165, 1.0).normalize(),
    ];
    let mut builder = Topo2DBuilder::new(generator as usize, Vec3::Z);
    for i in 0..3 {
        builder
            .clip_with_slot_result(neighbors[i] as usize, slots[i], directions[i])
            .unwrap();
    }
    assert_eq!(
        builder
            .as_gnomonic()
            .neighbor_indices_iter()
            .collect::<Vec<_>>(),
        neighbors.map(|id| id as usize)
    );
    let mut output = CellOutputBuffer::default();
    builder.to_vertex_data_full(&mut output).unwrap();
    let mut actual: Vec<_> = output
        .vertices
        .iter()
        .map(|&(mut key, _)| {
            key.sort_unstable();
            key
        })
        .collect();
    let mut expected = [
        [generator, neighbors[0], neighbors[1]],
        [generator, neighbors[1], neighbors[2]],
        [generator, neighbors[0], neighbors[2]],
    ];
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected);
    output.edge_neighbor_globals.sort_unstable();
    output.edge_neighbor_slots.sort_unstable();
    assert_eq!(output.edge_neighbor_globals, neighbors);
    assert_eq!(output.edge_neighbor_slots, slots);
}

#[test]
fn extraction_failure_reports_invalid_vertex_plane_metadata() {
    let mut builder = Topo2DBuilder::new(0, Vec3::Z);
    let gnomonic = builder.as_gnomonic_mut();
    gnomonic.poly_b.clear();
    gnomonic.poly_b.len = 3;
    gnomonic.poly_b.has_bounding_ref = false;
    gnomonic.poly_b.max_r2 = 1.0;
    gnomonic.poly_b.us[0] = 0.0;
    gnomonic.poly_b.vs[0] = 0.0;
    gnomonic.poly_b.us[1] = 0.5;
    gnomonic.poly_b.vs[1] = 0.0;
    gnomonic.poly_b.us[2] = 0.0;
    gnomonic.poly_b.vs[2] = 0.5;
    gnomonic.poly_b.vertex_planes[0] = (7, 8);
    gnomonic.poly_b.vertex_planes[1] = (8, 7);
    gnomonic.poly_b.vertex_planes[2] = (7, 7);
    gnomonic.poly_b.edge_planes[0] = 8;
    gnomonic.poly_b.edge_planes[1] = 7;
    gnomonic.poly_b.edge_planes[2] = 7;
    gnomonic.use_a = false;

    let mut buffer = CellOutputBuffer::default();
    buffer.vertices.push(([u32::MAX; 3], Vec3::X));
    buffer.edge_neighbor_globals.push(u32::MAX);
    buffer.edge_neighbor_slots.push(u32::MAX);
    assert_eq!(
        gnomonic.to_vertex_data_full(&mut buffer),
        Err(crate::live_dedup::CellFailure::NoValidSeed)
    );
    assert!(buffer.vertices.is_empty());
    assert!(buffer.edge_neighbor_globals.is_empty());
    assert!(buffer.edge_neighbor_slots.is_empty());

    assert_eq!(
        builder.debug_extraction_failure(),
        Some(ExtractionInvariantFailure::InvalidVertexPlane {
            vertex: 0,
            plane_a: 7,
            plane_b: 8,
            neighbor_index_count: 0,
        })
    );
}

#[test]
fn projection_invalid_is_classified_as_fallback_handoff() {
    assert_eq!(
        Topo2DBuilder::classify_clip_result(
            Err(crate::live_dedup::CellFailure::ProjectionInvalid,)
        ),
        Ok(BuilderClipOutcome::NeedsFallback(
            BuilderFallbackTrigger::ProjectionLimit
        ))
    );
}

#[test]
fn too_many_vertices_is_classified_as_polygon_fallback_handoff() {
    assert_eq!(
        Topo2DBuilder::classify_clip_result(Err(crate::live_dedup::CellFailure::TooManyVertices,)),
        Ok(BuilderClipOutcome::NeedsFallback(
            BuilderFallbackTrigger::PolygonVertexLimit
        ))
    );
}

#[test]
fn clipped_away_is_classified_as_exact_fallback_handoff() {
    assert_eq!(
        Topo2DBuilder::classify_clip_result(Err(crate::live_dedup::CellFailure::ClippedAway,)),
        Ok(BuilderClipOutcome::NeedsFallback(
            BuilderFallbackTrigger::ClippedAway
        ))
    );
}

#[test]
fn clipped_away_handoff_rebuilds_from_constraints() {
    let g = Vec3::Z;
    let h1 = Vec3::new(1.0, 0.0, 0.5).normalize();
    let h2 = Vec3::new(-0.5, 0.866, 0.5).normalize();
    let h3 = Vec3::new(-0.5, -0.866, 0.5).normalize();
    let mut builder = Topo2DBuilder::new(0, g);
    builder.clip_with_slot_policy(11, 21, h1).unwrap();
    builder.clip_with_slot_policy(12, 22, h2).unwrap();
    builder.clip_with_slot_policy(13, 23, h3).unwrap();

    // Model the gnomonic failure state: the accepted constraints are intact,
    // but the rounded chart polygon has collapsed below three vertices.
    let gnomonic = builder.as_gnomonic_mut();
    gnomonic.poly_a.len = 0;
    gnomonic.poly_b.len = 0;
    gnomonic.failed = Some(crate::live_dedup::CellFailure::ClippedAway);

    let switched = builder.try_enter_fallback(
        &fallback_points(g, h1, h2, h3),
        BuilderFallbackTrigger::ClippedAway,
    );
    assert!(switched);
    assert!(builder.is_bounded());
    let mut buffer = CellOutputBuffer::default();
    builder.to_vertex_data_full(&mut buffer).unwrap();
    assert_eq!(buffer.vertices.len(), 3);
}

#[test]
fn clipped_away_handoff_rejection_preserves_failed_builder() {
    let mut builder = Topo2DBuilder::new(0, Vec3::Z);
    let gnomonic = builder.as_gnomonic_mut();
    for (neighbor_idx, neighbor_slot) in [(11, 21), (12, 22), (13, 23), (14, 24)] {
        gnomonic.constraints.push(super::GnomonicConstraint {
            neighbor_idx,
            neighbor_slot,
        });
    }
    gnomonic.poly_a.len = 0;
    gnomonic.poly_b.len = 0;
    gnomonic.failed = Some(crate::live_dedup::CellFailure::ClippedAway);

    let eps = f32::EPSILON;
    let points = fallback_points4(
        Vec3::Z,
        Vec3::new(eps, 0.0, 1.0).normalize(),
        Vec3::new(-eps, 0.0, 1.0).normalize(),
        Vec3::new(0.0, eps, 1.0).normalize(),
        Vec3::new(0.0, -eps, 1.0).normalize(),
    );
    assert!(!builder.try_enter_fallback(&points, BuilderFallbackTrigger::ClippedAway));
    assert!(!builder.is_fallback());
    assert!(builder.is_failed());
    assert_eq!(
        builder.failure(),
        Some(crate::live_dedup::CellFailure::ClippedAway)
    );
}

#[test]
fn too_many_vertices_records_current_constraint_before_fallback() {
    let mut builder = Topo2DBuilder::new(0, Vec3::Z);
    let gnomonic = builder.as_gnomonic_mut();
    assert_eq!(
        gnomonic.commit_clip(ClipResult::TooManyVertices, 11, 21),
        Err(crate::live_dedup::CellFailure::TooManyVertices)
    );
    assert_eq!(gnomonic.constraints.len(), 1);
    assert_eq!(gnomonic.constraints[0].neighbor_idx, 11);
    assert_eq!(gnomonic.constraints[0].neighbor_slot, 21);
}

#[test]
fn polygon_vertex_limit_handoff_replays_overflowing_constraint() {
    let g = Vec3::new(0.0, 0.0, 1.0);
    let mut builder = Topo2DBuilder::new(0, g);

    let h1 = Vec3::new(1.0, 0.0, 0.5).normalize();
    let h2 = Vec3::new(-0.5, 0.866, 0.5).normalize();
    let h3 = Vec3::new(-0.5, -0.866, 0.5).normalize();
    let h4 = Vec3::new(0.0, 1.0, 0.75).normalize();

    assert_eq!(
        builder.clip_with_slot_edgecheck_policy(11, 21, h1),
        Ok(BuilderStepOutcome::Applied)
    );
    assert_eq!(
        builder.clip_with_slot_policy(12, 22, h2),
        Ok(BuilderStepOutcome::Applied)
    );
    assert_eq!(
        builder.clip_with_slot_policy(13, 23, h3),
        Ok(BuilderStepOutcome::Applied)
    );

    assert_eq!(
        builder
            .as_gnomonic_mut()
            .commit_clip(ClipResult::TooManyVertices, 14, 24),
        Err(crate::live_dedup::CellFailure::TooManyVertices)
    );

    let points = fallback_points4(g, h1, h2, h3, h4);
    assert!(builder.try_enter_fallback(&points, BuilderFallbackTrigger::PolygonVertexLimit));

    assert_eq!(builder.as_fallback().constraints.len(), 4);
    assert_eq!(builder.as_fallback().constraints[3].neighbor_idx, 14);
    assert_eq!(builder.as_fallback().constraints[3].neighbor_slot, 24);

    let mut buffer = CellOutputBuffer::default();
    builder
        .to_vertex_data_full(&mut buffer)
        .expect("polygon-cap fallback replay should produce extractable vertices");
    assert!(buffer.vertices.len() >= 3);
}

#[test]
fn fallback_handoff_switches_builder_variant_and_replays_constraints() {
    let g = Vec3::new(0.0, 0.0, 1.0);
    let mut builder = Topo2DBuilder::new(17, g);

    let h1 = Vec3::new(1.0, 0.0, 0.5).normalize();
    let h2 = Vec3::new(-0.5, 0.866, 0.5).normalize();
    let h3 = Vec3::new(-0.5, -0.866, 0.5).normalize();

    builder
        .clip_with_slot_edgecheck_policy(11, 21, h1)
        .expect("edgecheck clip should apply");
    builder
        .clip_with_slot_policy(12, 22, h2)
        .expect("normal clip should apply");
    builder
        .clip_with_slot_policy(13, 23, h3)
        .expect("normal clip should apply");

    let outcome =
        Topo2DBuilder::handle_clip_result(Err(crate::live_dedup::CellFailure::ProjectionInvalid))
            .expect("projection invalid should be converted to a fallback handoff");
    let points = fallback_points(g, h1, h2, h3);
    assert!(builder.try_enter_fallback(&points, BuilderFallbackTrigger::ProjectionLimit));

    assert_eq!(
        outcome,
        BuilderClipOutcome::NeedsFallback(BuilderFallbackTrigger::ProjectionLimit)
    );
    assert!(!builder.is_failed());
    assert!(builder.is_bounded());
    assert_eq!(builder.failure(), None);
    assert_eq!(builder.as_fallback().constraints.len(), 3);
    assert_eq!(builder.as_fallback().constraints[0].neighbor_idx, 11);
    assert_eq!(builder.as_fallback().constraints[0].neighbor_slot, 21);
    assert_eq!(builder.as_fallback().constraints[1].neighbor_idx, 12);
    assert_eq!(builder.as_fallback().constraints[2].neighbor_idx, 13);

    let mut buffer = CellOutputBuffer::default();
    builder
        .to_vertex_data_full(&mut buffer)
        .expect("fallback replay should produce extractable vertices");
    assert_eq!(buffer.vertices.len(), 3);
}

#[test]
fn fallback_reconstruction_preserves_constraint_order() {
    let g = Vec3::new(0.0, 0.0, 1.0);
    let mut builder = Topo2DBuilder::new(0, g);

    let h1 = Vec3::new(1.0, 0.0, 0.5).normalize();
    let h2 = Vec3::new(-0.5, 0.866, 0.5).normalize();
    let h3 = Vec3::new(-0.5, -0.866, 0.5).normalize();

    assert_eq!(
        builder.clip_with_slot_edgecheck_policy(11, 21, h1),
        Ok(BuilderStepOutcome::Applied)
    );
    assert_eq!(
        builder.clip_with_slot_policy(12, 22, h2),
        Ok(BuilderStepOutcome::Applied)
    );
    assert_eq!(
        builder.clip_with_slot_policy(13, 23, h3),
        Ok(BuilderStepOutcome::Applied)
    );

    let points = fallback_points(g, h1, h2, h3);
    assert!(builder.try_enter_fallback(&points, BuilderFallbackTrigger::ProjectionLimit));

    assert_eq!(builder.as_fallback().generator_idx, 0);
    assert_eq!(builder.as_fallback().constraints.len(), 3);
    assert_eq!(builder.as_fallback().constraints[0].neighbor_idx, 11);
    assert_eq!(builder.as_fallback().constraints[0].neighbor_slot, 21);
    assert_eq!(builder.as_fallback().constraints[1].neighbor_idx, 12);
    assert_eq!(builder.as_fallback().constraints[1].neighbor_slot, 22);
    assert_eq!(builder.as_fallback().constraints[2].neighbor_idx, 13);
    assert_eq!(builder.as_fallback().constraints[2].neighbor_slot, 23);
}

#[test]
fn fallback_reconstruction_normalizes_s2_constraints() {
    let g = Vec3::new(0.0, 0.0, 1.0002);
    let mut builder = Topo2DBuilder::new(0, g);

    // Off-unit S2 positions: the property under test is that the fallback
    // reconstruction normalizes what it reads from the `points` array
    // (`FallbackConstraint::from_neighbor(.., points[neighbor_idx])`). The
    // clip path itself has a canonicalized-unit precondition (debug-asserted
    // in `bisector_coefficients`; production inputs pass through
    // `canonicalize_unit_points`), so the clips receive the normalized forms
    // and only `points` carries the off-unit values.
    let h1 = Vec3::new(1.0, 0.0, 0.5).normalize() * 0.9997;
    let h2 = Vec3::new(-0.5, 0.866, 0.5).normalize() * 1.0003;
    let h3 = Vec3::new(-0.5, -0.866, 0.5).normalize() * 0.9998;

    builder
        .clip_with_slot_edgecheck_policy(11, 21, h1.normalize())
        .expect("edgecheck clip should apply");
    builder
        .clip_with_slot_policy(12, 22, h2.normalize())
        .expect("normal clip should apply");
    builder
        .clip_with_slot_policy(13, 23, h3.normalize())
        .expect("normal clip should apply");

    let points = fallback_points(g, h1, h2, h3);
    assert!(builder.try_enter_fallback(&points, BuilderFallbackTrigger::ProjectionLimit));

    let expected = |h: Vec3| {
        (glam::DVec3::new(g.x as f64, g.y as f64, g.z as f64).normalize()
            - glam::DVec3::new(h.x as f64, h.y as f64, h.z as f64).normalize())
        .normalize_or_zero()
    };
    for (constraint, h) in builder.as_fallback().constraints.iter().zip([h1, h2, h3]) {
        let diff = constraint.normal - expected(h);
        assert!(
            diff.length() < 1e-12,
            "fallback constraint did not normalize S2 inputs: diff={diff:?}"
        );
    }
}

#[test]
fn fallback_stale_corner_is_rebuilt_from_all_constraints() {
    let t = 0.2;
    let delta = 1.0e-6;
    let normal = |x: f64, y: f64, z: f64| glam::DVec3::new(x, y, z).normalize();
    let constraint = |normal: glam::DVec3, neighbor_idx: usize| FallbackConstraint {
        normal,
        neighbor_idx,
        neighbor_slot: neighbor_idx as u32,
    };

    // A/B/D/E bound a square around +Z. C cuts off the A/B corner, but the
    // incremental polygon deliberately retains the stale pre-C corner and
    // edge labels. This models the rare extraction fallthrough: exact A/B is
    // outside C, while C is far enough from the stale corner that the local
    // split-plane lookup does not attribute it.
    let constraints = vec![
        constraint(normal(1.0, 0.0, t), 11),               // A: x >= -t z
        constraint(normal(0.0, 1.0, t), 12),               // B: y >= -t z
        constraint(normal(-1.0, 0.0, t), 13),              // D: x <=  t z
        constraint(normal(0.0, -1.0, t), 14),              // E: y <=  t z
        constraint(normal(1.0, 1.0, 2.0 * t - delta), 15), // C
    ];
    let corner = |x: f64, y: f64| SphericalPolyVertex {
        position: glam::DVec3::new(x, y, 1.0).normalize(),
    };
    let builder = FallbackBuilder {
        generator_idx: 0,
        generator: glam::DVec3::Z,
        constraints,
        poly: SphericalPoly {
            vertices: vec![corner(-t, -t), corner(t, -t), corner(t, t), corner(-t, t)],
            // Each entry labels the outgoing edge; A is therefore the
            // incoming label at the first (stale) corner.
            edge_planes: vec![1, 2, 3, 0],
        },
    };

    let mut buffer = CellOutputBuffer::default();
    builder
        .to_vertex_data_full(&mut buffer)
        .expect("all-constraints retry should recover the cut corner");

    assert_eq!(buffer.vertices.len(), 5);
    assert!(!buffer.vertices.iter().any(|(key, _)| *key == [0, 11, 12]));
    assert!(buffer.vertices.iter().any(|(key, _)| *key == [0, 11, 15]));
    assert!(buffer.vertices.iter().any(|(key, _)| *key == [0, 12, 15]));
    for (_, position) in &buffer.vertices {
        let position = glam::DVec3::new(position.x as f64, position.y as f64, position.z as f64);
        assert!(
            builder
                .constraints
                .iter()
                .all(|constraint| constraint.normal.dot(position) >= -1.0e-7),
            "extracted vertex lies outside an accepted constraint: {position:?}"
        );
    }
}

/// Find an adversarial-but-legitimate f32 generator on the ring just above
/// the TangentBasis pole cutoff: |g|² − 1 within ~1 ulp of the z component
/// (any f32 normalization can land there), maximizing chart metric skew.
fn worst_ring_generator() -> Vec3 {
    // The exact f32 ring just above the -0.9999999 cutoff (`-1 + 2^-23`).
    #[allow(clippy::excessive_precision)]
    let z: f32 = -0.999_999_88;
    let mut worst = (0.0f64, Vec3::ZERO);
    // A legitimately-normalized f32 point with this z can carry any
    // tangential radius whose exact direction rounds its z here: the
    // half-ulp z freedom (±3e-8) is a ±12% radius band at this latitude.
    let r0 = (1.0f64 - (z as f64) * (z as f64)).max(0.0).sqrt();
    for k in 0..256 {
        let phi = (k as f64) * (std::f64::consts::TAU / 256.0);
        for fr in 0..400 {
            let f = 0.88 + (fr as f64) * (0.24 / 400.0);
            let x = (r0 * f * phi.cos()) as f32;
            let y = (r0 * f * phi.sin()) as f32;
            let g = glam::DVec3::new(x as f64, y as f64, z as f64);
            let delta = g.length_squared() - 1.0;
            // Prove this exact f32 vector can be emitted by the production
            // f64-normalize -> f32-round canonicalization, rather than merely
            // accepting a similar-sized norm error.
            let unit = g.normalize();
            let roundtrip = Vec3::new(unit.x as f32, unit.y as f32, unit.z as f32);
            if roundtrip != Vec3::new(x, y, z) {
                continue;
            }
            debug_assert!(delta.abs() <= 6.0e-8);
            let basis = TangentBasis::new(g);
            let inv_g2 = 1.0 / g.length_squared();
            let g11 = basis.t1.dot(basis.t1) * inv_g2;
            let g22 = basis.t2.dot(basis.t2) * inv_g2;
            let g12 = basis.t1.dot(basis.t2) * inv_g2;
            let dev = (g11 - 1.0).abs().max((g22 - 1.0).abs()).max(g12.abs());
            if dev > worst.0 {
                worst = (dev, Vec3::new(x, y, z));
            }
        }
    }
    assert!(
        worst.0 > 0.05,
        "expected large metric distortion on the cutoff ring, got {}",
        worst.0
    );
    worst.1
}

#[test]
fn polar_projection_limit_uses_chart_metric_bound() {
    let g = worst_ring_generator();
    let mut builder = Topo2DBuilder::new(0, g);
    let gnomonic = builder.as_gnomonic_mut();
    assert!(
        gnomonic.chart_metric_r2_scale > 1.5,
        "expected a strongly stretched polar chart, got scale {}",
        gnomonic.chart_metric_r2_scale
    );

    gnomonic.poly_b.clear();
    gnomonic.poly_b.len = 3;
    gnomonic.poly_b.has_bounding_ref = false;
    // The legacy unscaled radius appears 10% inside the permitted chart,
    // while the true metric-bound radius is already beyond the limit.
    let legacy_min_cos = MIN_PROJECTION_COS * 1.1;
    gnomonic.poly_b.max_r2 = (1.0 / (legacy_min_cos * legacy_min_cos)) - 1.0;

    let err = gnomonic
        .commit_clip(ClipResult::Changed, 1, u32::MAX)
        .expect_err("metric-stretched chart must hand off at the projection limit");
    assert_eq!(err, crate::live_dedup::CellFailure::ProjectionInvalid);
}

/// Build a small cell around `g` from neighbors at angular distance `2*theta`
/// spread over azimuths, using real f32 unit points.
fn clip_ring_neighbors(
    builder: &mut Topo2DBuilder,
    g: Vec3,
    theta: f64,
    count: usize,
) -> Vec<Vec3> {
    let gd = glam::DVec3::new(g.x as f64, g.y as f64, g.z as f64).normalize();
    // Any orthonormal frame for placing neighbors (exactness not needed here).
    let helper = if gd.z.abs() < 0.9 {
        glam::DVec3::Z
    } else {
        glam::DVec3::X
    };
    let e1 = (helper - gd * helper.dot(gd)).normalize();
    let e2 = gd.cross(e1);
    let mut pts = Vec::new();
    for i in 0..count {
        let az = (i as f64) * std::f64::consts::TAU / (count as f64);
        let dir = e1 * az.cos() + e2 * az.sin();
        let p = (gd * (2.0 * theta).cos() + dir * (2.0 * theta).sin()).normalize();
        let p32 = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
        builder
            .clip_with_slot_result(100 + i, 100 + i as u32, p32)
            .expect("neighbor clip");
        pts.push(p32);
    }
    pts
}

/// SMOKING GUN (pre-fix): on a worst-ring generator, the scalar termination
/// certificate accepts an unseen-dot bound while a candidate AT that bound
/// still produces a `Changed` clip — i.e. `can_terminate` is unsound under
/// near-pole chart metric distortion. After the metric-bound fix this must
/// no longer be constructible.
#[test]
fn polar_termination_certificate_soundness() {
    let g = worst_ring_generator();
    let gd = glam::DVec3::new(g.x as f64, g.y as f64, g.z as f64);

    let theta = 0.01f64;
    let mut builder = Topo2DBuilder::new(0, g);
    clip_ring_neighbors(&mut builder, g, theta, 6);
    assert!(builder.is_bounded());

    // True max vertex angle from extracted chart vertices vs the claimed one.
    let (claimed, true_max) = {
        let gn = builder.as_gnomonic();
        let poly = gn.current_poly();
        let claimed = (1.0 / (1.0 + poly.max_r2).sqrt()).acos();
        let mut true_max = 0.0f64;
        for i in 0..poly.len {
            let p = gn.basis.g + gn.basis.t1 * poly.us[i] + gn.basis.t2 * poly.vs[i];
            let ang = (p.dot(gd) / (p.length() * gd.length()))
                .clamp(-1.0, 1.0)
                .acos();
            true_max = true_max.max(ang);
        }
        (claimed, true_max)
    };
    let pad = 8.0 * f32::EPSILON as f64;
    eprintln!(
        "claimed theta_max = {claimed:.9}, true = {true_max:.9}, err = {:.3e} (pad {pad:.3e})",
        true_max - claimed
    );

    // Search for a violating candidate: direction of the true-farthest vertex,
    // at angles gamma where the certificate claims safety.
    let (vdir, _) = {
        let gn = builder.as_gnomonic();
        let poly = gn.current_poly();
        let mut best = (glam::DVec3::ZERO, 0.0f64);
        for i in 0..poly.len {
            let p = gn.basis.g + gn.basis.t1 * poly.us[i] + gn.basis.t2 * poly.vs[i];
            let ang = (p.dot(gd) / (p.length() * gd.length()))
                .clamp(-1.0, 1.0)
                .acos();
            if ang > best.1 {
                best = (p.normalize(), ang);
            }
        }
        best
    };
    let gdn = gd.normalize();
    let tangent = (vdir - gdn * vdir.dot(gdn)).normalize();

    let mut violations = 0usize;
    for step in 0..2000 {
        let gamma = 2.0 * (claimed + pad) + 1.0e-6 + (step as f64) * 1.0e-6;
        let c = (gdn * gamma.cos() + tangent * gamma.sin()).normalize();
        let c32 = Vec3::new(c.x as f32, c.y as f32, c.z as f32);
        let dist_sq = crate::fp::dist_sq3_f32(g.x, g.y, g.z, c32.x, c32.y, c32.z);
        if !builder.can_terminate(dist_sq) {
            continue; // certificate (correctly) refuses; not a candidate
        }
        // Certificate claims: nothing at or beyond this dot can cut the cell.
        // Replay the exact clip decision for this candidate.
        let gn = builder.as_gnomonic();
        let (a, b, cc) = gn.bisector_coefficients(c32);
        let hp = HalfPlane::new_unnormalized(a, b, cc, 0);
        let poly = gn.current_poly();
        let cuts = (0..poly.len).any(|i| hp.signed_dist(poly.us[i], poly.vs[i]) < 0.0);
        if cuts {
            violations += 1;
        }
    }
    eprintln!("violations found: {violations}");
    assert_eq!(
        violations, 0,
        "can_terminate accepted a bound while a candidate at that bound still cuts the cell"
    );
}

/// SMOKING GUN, take 2: elongate the cell along the chart's stretched axis so
/// `max_r2` is set by a distorted vertex. The scalar termination certificate
/// must never accept a bound while a candidate at that bound still cuts.
#[test]
fn polar_termination_certificate_soundness_elongated() {
    let g = worst_ring_generator();
    let gd = glam::DVec3::new(g.x as f64, g.y as f64, g.z as f64);
    let basis = TangentBasis::new(gd);
    // Chart axes as 3D unit directions (the stretch lives along these).
    let e1 = basis.t1.normalize();
    let e2 = basis.t2.normalize();
    let gdn = gd.normalize();

    let theta = 0.01f64;
    let mut builder = Topo2DBuilder::new(0, g);
    // Tight walls along ±e2, far walls along ±e1 → far vertices lie in the
    // e1 direction where the chart metric is distorted.
    let mut place = |dir: glam::DVec3, ang: f64, idx: usize| {
        let p = (gdn * ang.cos() + dir * ang.sin()).normalize();
        let p32 = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
        builder
            .clip_with_slot_result(100 + idx, 100 + idx as u32, p32)
            .expect("neighbor clip");
    };
    place(e2, 2.0 * theta, 0);
    place(-e2, 2.0 * theta, 1);
    place(e1, 4.0 * theta, 2);
    place(-e1, 4.0 * theta, 3);
    assert!(builder.is_bounded());

    let (claimed, true_max) = {
        let gn = builder.as_gnomonic();
        let poly = gn.current_poly();
        let claimed = (1.0 / (1.0 + poly.max_r2).sqrt()).acos();
        let mut true_max = 0.0f64;
        for i in 0..poly.len {
            let p = gn.basis.g + gn.basis.t1 * poly.us[i] + gn.basis.t2 * poly.vs[i];
            let ang = (p.dot(gd) / (p.length() * gd.length()))
                .clamp(-1.0, 1.0)
                .acos();
            true_max = true_max.max(ang);
        }
        (claimed, true_max)
    };
    let pad = 8.0 * f32::EPSILON as f64;
    eprintln!(
        "claimed theta_max = {claimed:.9}, true = {true_max:.9}, err = {:.3e} (pad {pad:.3e})",
        true_max - claimed
    );

    // Candidates along the elongated (distorted) axis, at angles the
    // certificate believes are beyond the security radius.
    let mut violations = 0usize;
    let mut first: Option<f64> = None;
    for step in 0..4000 {
        let gamma = 2.0 * (claimed + pad) + 1.0e-6 + (step as f64) * 2.0e-6;
        for dir in [e1, -e1] {
            let c = (gdn * gamma.cos() + dir * gamma.sin()).normalize();
            let c32 = Vec3::new(c.x as f32, c.y as f32, c.z as f32);
            let dist_sq = crate::fp::dist_sq3_f32(g.x, g.y, g.z, c32.x, c32.y, c32.z);
            if !builder.can_terminate(dist_sq) {
                continue;
            }
            let gn = builder.as_gnomonic();
            let (a, b, cc) = gn.bisector_coefficients(c32);
            let hp = HalfPlane::new_unnormalized(a, b, cc, 0);
            let poly = gn.current_poly();
            if (0..poly.len).any(|i| hp.signed_dist(poly.us[i], poly.vs[i]) < 0.0) {
                violations += 1;
                first.get_or_insert(gamma);
            }
        }
    }
    eprintln!("violations found: {violations} (first at gamma = {first:?})");
    assert_eq!(
        violations, 0,
        "can_terminate accepted a bound while a candidate at that bound still cuts the cell"
    );
}

fn canonicalize_test_candidate(p: glam::DVec3) -> Vec3 {
    let input = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
    let unit = input.as_dvec3().normalize();
    Vec3::new(unit.x as f32, unit.y as f32, unit.z as f32)
}

#[test]
fn threshold_adjacent_real_cutters_are_unchanged() {
    let fixtures = [
        (Vec3::Z, 1.0e-5, "tiny"),
        (Vec3::Z, 0.20, "cos2-positive"),
        (
            Vec3::Z,
            std::f64::consts::FRAC_PI_4 - crate::tolerances::TERMINATION_ANGLE_PAD - 2.0e-7,
            "cos2-near-positive",
        ),
        (
            Vec3::Z,
            std::f64::consts::FRAC_PI_4 - crate::tolerances::TERMINATION_ANGLE_PAD + 2.0e-7,
            "cos2-near-negative",
        ),
        (worst_ring_generator(), 0.01, "polar"),
    ];

    let mut accepted_total = 0usize;
    for (generator, theta, label) in fixtures {
        let mut builder = Topo2DBuilder::new(0, generator);
        clip_ring_neighbors(&mut builder, generator, theta, 8);
        assert!(builder.is_bounded(), "{label}: bounded fixture");
        assert!(!builder.is_fallback(), "{label}: gnomonic fixture");

        // Populate the production threshold cache before borrowing the
        // polygon used to aim candidates at every extremal direction.
        assert!(!builder.can_terminate(0.0));
        let threshold_f64 = builder.as_gnomonic().term_threshold_cache;
        let threshold = threshold_f64 as f32;
        let directions = {
            let gnomonic = builder.as_gnomonic();
            let polygon = gnomonic.current_poly();
            let generator_unit = gnomonic.generator.normalize();
            (0..polygon.len)
                .map(|i| {
                    let vertex = (gnomonic.basis.g
                        + gnomonic.basis.t1 * polygon.us[i]
                        + gnomonic.basis.t2 * polygon.vs[i])
                        .normalize();
                    (vertex - generator_unit * vertex.dot(generator_unit)).normalize()
                })
                .collect::<Vec<_>>()
        };

        let generator_unit = generator.as_dvec3().normalize();
        // Aim at the raw comparison boundary itself. The guard
        // intentionally moves this farther out than the purely geometric
        // 2*cell-radius boundary, especially for a tiny cell where d(cos)/dθ
        // is small.
        let boundary = 2.0 * (0.5 * threshold_f64.sqrt()).min(1.0).asin();
        let angular_step = (f32::EPSILON as f64) / 4.0;
        let mut accepted_near = 0usize;
        let mut seen = std::collections::HashSet::new();
        for direction in directions {
            for step in -96..=96 {
                let gamma = boundary + step as f64 * angular_step;
                let candidate = canonicalize_test_candidate(
                    generator_unit * gamma.cos() + direction * gamma.sin(),
                );
                let variants = [
                    candidate,
                    canonicalize_test_candidate(glam::DVec3::new(
                        candidate.x.next_down() as f64,
                        candidate.y as f64,
                        candidate.z as f64,
                    )),
                    canonicalize_test_candidate(glam::DVec3::new(
                        candidate.x.next_up() as f64,
                        candidate.y as f64,
                        candidate.z as f64,
                    )),
                    canonicalize_test_candidate(glam::DVec3::new(
                        candidate.x as f64,
                        candidate.y.next_down() as f64,
                        candidate.z as f64,
                    )),
                    canonicalize_test_candidate(glam::DVec3::new(
                        candidate.x as f64,
                        candidate.y.next_up() as f64,
                        candidate.z as f64,
                    )),
                    canonicalize_test_candidate(glam::DVec3::new(
                        candidate.x as f64,
                        candidate.y as f64,
                        candidate.z.next_down() as f64,
                    )),
                    canonicalize_test_candidate(glam::DVec3::new(
                        candidate.x as f64,
                        candidate.y as f64,
                        candidate.z.next_up() as f64,
                    )),
                ];

                for candidate in variants {
                    if !seen.insert(candidate.to_array().map(f32::to_bits)) {
                        continue;
                    }
                    let dist_sq = crate::fp::dist_sq3_f32(
                        generator.x,
                        generator.y,
                        generator.z,
                        candidate.x,
                        candidate.y,
                        candidate.z,
                    );
                    if !builder.can_terminate(dist_sq) {
                        continue;
                    }
                    accepted_total += 1;
                    if (dist_sq - threshold).abs() <= 32.0 * f32::EPSILON {
                        accepted_near += 1;
                    }
                    assert!(
                        builder.candidate_would_be_unchanged(candidate),
                        "{label}: accepted threshold candidate cuts: \
                         dist_sq={dist_sq:?}, threshold={threshold:?}, gamma={gamma:?}, \
                         candidate={candidate:?}"
                    );
                }
            }
        }
        assert!(
            accepted_near > 0,
            "{label}: fixture did not accept a threshold-adjacent candidate"
        );
    }
    assert!(
        accepted_total > 100,
        "candidate corpus was unexpectedly small"
    );
}

#[test]
fn extraction_ignores_padding_but_rejects_each_invalid_live_lane() {
    let mut builder = Topo2DBuilder::new(0, Vec3::Z);
    for (i, direction) in [
        Vec3::new(0.25, 0.0, 1.0),
        Vec3::new(-0.125, 0.2165, 1.0),
        Vec3::new(-0.125, -0.2165, 1.0),
    ]
    .into_iter()
    .enumerate()
    {
        builder
            .clip_with_slot_result(i + 1, i as u32 + 1, direction.normalize())
            .unwrap();
    }
    let mut expected = CellOutputBuffer::default();
    builder.to_vertex_data_full(&mut expected).unwrap();
    assert_eq!(expected.vertices.len(), 3);
    {
        let inner = builder.as_gnomonic_mut();
        let poly = if inner.use_a {
            &mut inner.poly_a
        } else {
            &mut inner.poly_b
        };
        poly.us[3..].fill(f64::NAN);
        poly.vs[3..].fill(f64::INFINITY);
    }
    let mut actual = CellOutputBuffer::default();
    builder.to_vertex_data_full(&mut actual).unwrap();
    assert_eq!(actual.vertices, expected.vertices);
    assert_eq!(actual.edge_neighbor_slots, expected.edge_neighbor_slots);
    for i in 0..3 {
        let old = {
            let inner = builder.as_gnomonic_mut();
            let poly = if inner.use_a {
                &mut inner.poly_a
            } else {
                &mut inner.poly_b
            };
            std::mem::replace(&mut poly.us[i], f64::NAN)
        };
        assert_eq!(
            builder.to_vertex_data_full(&mut actual),
            Err(CellFailure::NoValidSeed)
        );
        assert!(actual.vertices.is_empty());
        assert!(actual.edge_neighbor_slots.is_empty());
        let inner = builder.as_gnomonic_mut();
        let poly = if inner.use_a {
            &mut inner.poly_a
        } else {
            &mut inner.poly_b
        };
        poly.us[i] = old;
    }
}

/// Brute-force soundness of the fallback security radius: once it accepts a
/// bound, no site at or beyond that bound may change the polygon.
#[test]
fn fallback_termination_is_sound_and_refuses_unbounded_or_wide_cells() {
    let g = Vec3::new(0.36, -0.48, 0.8).normalize();
    for theta in [1.0e-4f64, 1.0e-2, 0.3, 0.7] {
        let gd = g.as_dvec3().normalize();
        let axis = gd.any_orthonormal_vector();
        let axis2 = gd.cross(axis);
        let site = |radius: f64, phi: f64| {
            let dir = axis * phi.cos() + axis2 * phi.sin();
            canonicalize_test_candidate(gd * radius.cos() + dir * radius.sin())
        };
        let mut points = vec![g];
        let mut builder = Topo2DBuilder::new(0, g);
        for k in 0..7 {
            // Uneven ring, so the farthest vertex dominates.
            let radius = 2.0 * theta * (1.0 + 0.15 * (k % 3) as f64);
            let p = site(radius, k as f64 * std::f64::consts::TAU / 7.0);
            points.push(p);
            builder.clip_with_slot(k + 1, k as u32 + 1, p).unwrap();
        }
        assert!(builder.try_enter_fallback(&points, BuilderFallbackTrigger::ProjectionLimit));
        assert!(!builder.can_terminate(0.0));
        let threshold = builder.as_fallback().termination_threshold().unwrap();
        let boundary = 2.0 * (0.5 * threshold.sqrt()).min(1.0).asin();

        let mut accepted = 0;
        for step in 0..720 {
            let phi = step as f64 * std::f64::consts::TAU / 720.0;
            for scale in [0.999, 1.0, 1.000_01, 1.001, 1.1] {
                let h = site(boundary * scale, phi);
                if !builder.can_terminate(crate::fp::dist_sq3_f32(g.x, g.y, g.z, h.x, h.y, h.z)) {
                    continue;
                }
                accepted += 1;
                let normal = super::FallbackConstraint::from_neighbor(gd, 99, 99, h).normal;
                assert!(
                    builder
                        .as_fallback()
                        .poly
                        .vertices
                        .iter()
                        .all(|v| normal.dot(v.position) >= 0.0),
                    "theta={theta} phi={phi} scale={scale}"
                );
            }
        }
        assert!(accepted > 720, "theta={theta}: certificate must be usable");
    }

    // Two constraints leave synthetic bounding edges: never terminate.
    let points = [g, Vec3::X, Vec3::Y];
    let mut open = Topo2DBuilder::new(0, g);
    open.clip_with_slot(1, 1, points[1]).unwrap();
    open.clip_with_slot(2, 2, points[2]).unwrap();
    assert!(open.try_enter_fallback(&points, BuilderFallbackTrigger::ProjectionLimit));
    assert!(!open.can_terminate(4.0));
}
