use super::*;
use crate::test_support::{effective_arrays, effective_generators, fib_sphere};
use glam::Vec3;

/// A single triangular cell: its three edges are each used once, and the
/// sphere has no boundary, so all three are unpaired interior edges —
/// not strictly valid, with every vertex index in range.
fn invalid_diagram() -> SphericalVoronoi {
    // One generator => one cell (num_cells mirrors generator count).
    SphericalVoronoi::from_raw_parts(
        vec![Vec3::new(0.0, 0.0, 1.0)],
        vec![
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
        vec![crate::diagram::VoronoiCell::new(0, 3)],
        vec![0, 1, 2],
        None,
    )
}

#[test]
fn report_detects_two_position_cycle_without_an_adjacent_zero_edge() {
    let diagram = SphericalVoronoi::from_raw_parts(
        vec![Vec3::new(0.0, 0.0, 1.0)],
        vec![
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        vec![crate::diagram::VoronoiCell::new(0, 4)],
        vec![0, 1, 2, 3],
        None,
    );
    let report = validate(&diagram);
    assert_eq!(report.zero_length_edges, 0);
    assert_eq!(report.cells_with_fewer_than_three_stored_positions, 1);
    assert!(report
        .representation_notes()
        .iter()
        .any(|note| note.contains("fewer than three stored positions")));
}

#[test]
fn verify_gate_errors_only_when_enabled_and_invalid() {
    const CHILD_ENV: &str = "VORONOI_MESH_VERIFY_GATE_CHILD";
    let diagram = invalid_diagram();
    assert!(!validate(&diagram).is_strictly_valid());

    if let Ok(case) = std::env::var(CHILD_ENV) {
        let result = verify_sphere_if_enabled(&diagram);
        match case.as_str() {
            "disabled" => assert!(
                result.is_ok(),
                "disabled gate must not error even on an invalid diagram"
            ),
            "enabled" => match result.expect_err("enabled gate must reject invalid output") {
                crate::VoronoiError::ComputationFailed(msg) => {
                    assert!(msg.contains("VORONOI_MESH_VERIFY"), "message: {msg}");
                }
                other => panic!("unexpected error variant: {other:?}"),
            },
            other => panic!("unknown child case {other}"),
        }
        return;
    }

    let run_child = |case: &str, enabled: bool| {
        let mut command =
            std::process::Command::new(std::env::current_exe().expect("unit-test executable path"));
        command
            .arg("--exact")
            .arg("validation::verify_gate_tests::verify_gate_errors_only_when_enabled_and_invalid")
            .arg("--nocapture")
            .env(CHILD_ENV, case);
        if enabled {
            command.env("VORONOI_MESH_VERIFY", "1");
        } else {
            command.env_remove("VORONOI_MESH_VERIFY");
        }
        let output = command.output().expect("run isolated verification case");
        assert!(
            output.status.success(),
            "verification child {case} failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    };

    for (case, enabled) in [("disabled", false), ("enabled", true)] {
        run_child(case, enabled);
    }
}

fn cells_from_cycles(cycles: &[Vec<u32>]) -> (Vec<crate::diagram::VoronoiCell>, Vec<u32>) {
    let mut cells = Vec::with_capacity(cycles.len());
    let mut indices = Vec::new();
    for cycle in cycles {
        let start = u32::try_from(indices.len()).expect("test cell-index start fits u32");
        let count = u16::try_from(cycle.len()).expect("test cell cycle fits u16");
        indices.extend_from_slice(cycle);
        cells.push(crate::diagram::VoronoiCell::new(start, count));
    }
    (cells, indices)
}

fn assert_strict_reason(
    generators: &[Vec3],
    vertices: &[Vec3],
    cells: &[crate::diagram::VoronoiCell],
    cell_indices: &[u32],
    expected: &'static str,
) {
    assert_eq!(generators.len(), cells.len(), "test fixture cardinality");
    let diagram = diagram_from_effective(generators, vertices, cells, cell_indices);
    assert!(fast::validate_clean(&diagram).is_none(), "{expected}");
    let report = validate(&diagram);
    let count = match expected {
        "off-sphere vertex" => report.vertices_off_sphere,
        "invalid vertex reference" => report.invalid_vertex_references,
        "duplicate vertex in cell" => report.cells_with_duplicate_vertices,
        "degenerate cell" => report.degenerate_cells,
        "duplicate cell" => report.duplicate_cells_count,
        "low-incidence vertex" => report.low_incidence_vertices,
        "unpaired, overused, or misoriented edge" => {
            report.boundary_edges + report.overused_edges + report.same_direction_edge_pairs
        }
        "antipodal edge" => report.antipodal_edges,
        "disconnected subdivision" => report.connected_components - 1,
        "bad euler characteristic" => (report.euler_characteristic != 2) as usize,
        other => panic!("unknown reason {other}"),
    };
    assert!(count > 0, "{expected}: {}", report.headline());
    assert!(!report.is_strictly_valid());
}

fn diagram_from_effective(
    generators: &[Vec3],
    vertices: &[Vec3],
    cells: &[crate::diagram::VoronoiCell],
    cell_indices: &[u32],
) -> SphericalVoronoi {
    assert_eq!(generators.len(), cells.len(), "test fixture cardinality");
    SphericalVoronoi::from_raw_parts(
        generators.to_vec(),
        vertices.to_vec(),
        cells.to_vec(),
        cell_indices.to_vec(),
        None,
    )
}

#[test]
fn a_duplicated_cell_is_rejected() {
    let good = crate::compute(&fib_sphere(64)).expect("compute");
    assert!(fast::validate_clean(&good).is_some());
    let (vertices, mut cells, mut indices) = effective_arrays(&good);
    let first = cells[0];
    let start = indices.len() as u32;
    indices.extend_from_within(first.vertex_start()..first.vertex_start() + first.vertex_count());
    cells.push(crate::diagram::VoronoiCell::new(
        start,
        first.vertex_count() as u16,
    ));
    let generators = vec![Vec3::Z; cells.len()];
    assert_strict_reason(&generators, &vertices, &cells, &indices, "duplicate cell");
}

#[test]
fn weld_map_policy_matches_between_fast_gate_and_report() {
    let good = crate::compute(&fib_sphere(64)).expect("compute");
    let generators = effective_generators(&good);
    let (vertices, cells, indices) = effective_arrays(&good);
    let first = cells[0];
    let second = cells[1];
    assert_ne!(
        &indices[first.vertex_start()..first.vertex_start() + first.vertex_count()],
        &indices[second.vertex_start()..second.vertex_start() + second.vertex_count()],
        "fixture cells must differ",
    );

    let mut weld_map: Vec<u32> = (0..cells.len() as u32).collect();
    weld_map[1] = 0;
    let corrupt =
        SphericalVoronoi::from_raw_parts(generators, vertices, cells, indices, Some(weld_map));

    assert!(fast::validate_clean(&corrupt).is_none());
    let report = validate_impl(&corrupt);
    assert_eq!(report.welded_twin_cells, 1);
    assert_eq!(report.weld_map_issues, 1);
    assert!(!report.is_strictly_valid());
}

#[test]
fn strict_negative_controls_pin_shared_reasons() {
    let good = crate::compute(&fib_sphere(64)).expect("compute");
    let base_generators = effective_generators(&good);
    let (base_vertices, base_cells, base_indices) = effective_arrays(&good);

    let low_incidence = invalid_diagram();
    let low_incidence_generators = effective_generators(&low_incidence);
    let (vertices, cells, indices) = effective_arrays(&low_incidence);
    assert_strict_reason(
        &low_incidence_generators,
        &vertices,
        &cells,
        &indices,
        "low-incidence vertex",
    );

    // Invalid vertex id: both representations can carry a structurally
    // valid live span whose contents reference past the vertex buffer.
    let mut indices = base_indices.clone();
    indices[base_cells[0].vertex_start()] = base_vertices.len() as u32;
    assert_strict_reason(
        &base_generators,
        &base_vertices,
        &base_cells,
        &indices,
        "invalid vertex reference",
    );

    // Isolate degeneracy before global edge/incidence checks by shortening
    // one live span to two distinct ids.
    let mut cells = base_cells.clone();
    cells[0] = crate::diagram::VoronoiCell::new(cells[0].vertex_start() as u32, 2);
    assert_strict_reason(
        &base_generators,
        &base_vertices,
        &cells,
        &base_indices,
        "degenerate cell",
    );

    let mut indices = base_indices.clone();
    let repeated = base_cells
        .iter()
        .find(|cell| cell.vertex_count() >= 4)
        .copied()
        .expect("baseline cell with at least four vertices");
    let start = repeated.vertex_start();
    indices[start + 2] = indices[start];
    assert_strict_reason(
        &base_generators,
        &base_vertices,
        &base_cells,
        &indices,
        "duplicate vertex in cell",
    );

    let mut generators = base_generators.clone();
    let mut cells = base_cells.clone();
    let mut indices = base_indices.clone();
    let source = base_cells[0];
    let span = &base_indices[source.vertex_start()..source.vertex_start() + source.vertex_count()];
    let start = indices.len();
    indices.extend_from_slice(span);
    cells.push(crate::diagram::VoronoiCell::new(
        start as u32,
        span.len() as u16,
    ));
    generators.push(Vec3::Z);
    assert_strict_reason(
        &generators,
        &base_vertices,
        &cells,
        &indices,
        "duplicate cell",
    );

    // Reversing one otherwise-valid cell preserves ids, signatures, and
    // incidence while making its shared edges use the same direction.
    let mut indices = base_indices.clone();
    let start = base_cells[0].vertex_start();
    let end = start + base_cells[0].vertex_count();
    indices[start..end].reverse();
    assert_strict_reason(
        &base_generators,
        &base_vertices,
        &base_cells,
        &indices,
        "unpaired, overused, or misoriented edge",
    );

    // Add a distinct triangular face using one already-paired edge. No
    // referenced incidence falls, so grouped-edge classification is the
    // first failing global fact.
    let mut generators = base_generators.clone();
    let mut cells = base_cells.clone();
    let mut indices = base_indices.clone();
    let first = &base_indices
        [base_cells[0].vertex_start()..base_cells[0].vertex_start() + base_cells[0].vertex_count()];
    let a = first[0];
    let b = first[1];
    let x = (0..base_vertices.len() as u32)
        .find(|v| *v != a && *v != b && !first.contains(v))
        .expect("unrelated existing vertex");
    let new_start = indices.len();
    indices.extend_from_slice(&[a, b, x]);
    cells.push(crate::diagram::VoronoiCell::new(new_start as u32, 3));
    generators.push(Vec3::Z);
    assert_strict_reason(
        &generators,
        &base_vertices,
        &cells,
        &indices,
        "unpaired, overused, or misoriented edge",
    );

    // Geometry-only corruption leaves every combinatorial fact intact.
    let mut vertices = base_vertices.clone();
    let first = &base_indices
        [base_cells[0].vertex_start()..base_cells[0].vertex_start() + base_cells[0].vertex_count()];
    vertices[first[1] as usize] = -vertices[first[0] as usize];
    assert_strict_reason(
        &base_generators,
        &vertices,
        &base_cells,
        &base_indices,
        "antipodal edge",
    );

    // Two disjoint valid spheres retain local validity and Euler=4; the
    // connectivity check deliberately precedes Euler.
    let mut generators = base_generators.clone();
    generators.extend_from_slice(&base_generators);
    let mut vertices = base_vertices.clone();
    let vertex_offset = vertices.len() as u32;
    vertices.extend_from_slice(&base_vertices);
    let mut cells = base_cells.clone();
    let mut indices = base_indices.clone();
    for cell in &base_cells {
        let span = &base_indices[cell.vertex_start()..cell.vertex_start() + cell.vertex_count()];
        let start = indices.len();
        indices.extend(span.iter().map(|v| *v + vertex_offset));
        cells.push(crate::diagram::VoronoiCell::new(
            start as u32,
            span.len() as u16,
        ));
    }
    assert_strict_reason(
        &generators,
        &vertices,
        &cells,
        &indices,
        "disconnected subdivision",
    );

    // A 3x3 periodic quadrangulation is connected, closed, oriented, and
    // has degree-four vertices, but V-E+F = 9-18+9 = 0.
    let torus_points: Vec<Vec3> = (0..9)
        .map(|i| {
            let angle = std::f32::consts::TAU * i as f32 / 9.0;
            Vec3::new(angle.cos(), angle.sin(), 0.5).normalize()
        })
        .collect();
    let mut cycles = Vec::with_capacity(9);
    let vertex = |x: usize, y: usize| ((y % 3) * 3 + (x % 3)) as u32;
    for y in 0..3 {
        for x in 0..3 {
            cycles.push(vec![
                vertex(x, y),
                vertex(x + 1, y),
                vertex(x + 1, y + 1),
                vertex(x, y + 1),
            ]);
        }
    }
    let (cells, indices) = cells_from_cycles(&cycles);
    assert_strict_reason(
        &torus_points,
        &torus_points,
        &cells,
        &indices,
        "bad euler characteristic",
    );
}

#[test]
fn strict_self_loop_reason_is_dominated_by_cell_checks() {
    // Exhaustive small cycles prove the ordering invariant: an adjacent
    // repeated id is either a duplicate id, or the one-vertex wraparound
    // case is already degenerate.
    for len in 1..=4 {
        for mut code in 0..3usize.pow(len as u32) {
            let mut cycle = vec![0u32; len];
            for value in &mut cycle {
                *value = (code % 3) as u32;
                code /= 3;
            }
            let has_self_loop = (0..len).any(|i| cycle[i] == cycle[(i + 1) % cycle.len()]);
            if !has_self_loop {
                continue;
            }
            let mut distinct = cycle.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert!(distinct.len() < cycle.len() || distinct.len() < 3);
        }
    }

    let generators = [Vec3::Z];
    let vertices = [Vec3::X, Vec3::Y, Vec3::Z];
    for (cycle, expected) in [
        (vec![0], "degenerate cell"),
        (vec![0, 0], "duplicate vertex in cell"),
        (vec![0, 1, 1], "duplicate vertex in cell"),
    ] {
        let (cells, indices) = cells_from_cycles(&[cycle]);
        assert_strict_reason(&generators, &vertices, &cells, &indices, expected);
    }

    let (cells, indices) = cells_from_cycles(&[vec![0, 1, 1]]);
    let report = validate_impl(&diagram_from_effective(
        &generators,
        &vertices,
        &cells,
        &indices,
    ));
    assert_eq!(report.self_loop_edges, 1);
}

#[test]
fn report_pins_edge_use_classifications() {
    let boundary = validate_impl(&invalid_diagram());
    assert_eq!(boundary.boundary_edges, 3);
    assert_eq!(boundary.overused_edges, 0);
    assert_eq!(boundary.same_direction_edge_pairs, 0);

    let good = crate::compute(&fib_sphere(64)).expect("compute");
    let generators = effective_generators(&good);
    let (vertices, cells, base_indices) = effective_arrays(&good);

    let mut reversed_indices = base_indices.clone();
    let start = cells[0].vertex_start();
    let end = start + cells[0].vertex_count();
    reversed_indices[start..end].reverse();
    let reversed = validate_impl(&diagram_from_effective(
        &generators,
        &vertices,
        &cells,
        &reversed_indices,
    ));
    assert_eq!(reversed.boundary_edges, 0);
    assert_eq!(reversed.overused_edges, 0);
    assert!(reversed.same_direction_edge_pairs > 0);

    let mut duplicate_generators = generators.clone();
    duplicate_generators.push(Vec3::Z);
    let mut duplicate_cells = cells.clone();
    let mut duplicate_indices = base_indices.clone();
    let source = cells[0];
    let span = &base_indices[source.vertex_start()..source.vertex_start() + source.vertex_count()];
    let duplicate_start = duplicate_indices.len();
    duplicate_indices.extend_from_slice(span);
    duplicate_cells.push(crate::diagram::VoronoiCell::new(
        duplicate_start as u32,
        span.len() as u16,
    ));
    let overused = validate_impl(&diagram_from_effective(
        &duplicate_generators,
        &vertices,
        &duplicate_cells,
        &duplicate_indices,
    ));
    assert_eq!(overused.boundary_edges, 0);
    assert_eq!(overused.overused_edges, span.len());
    assert_eq!(overused.same_direction_edge_pairs, 0);
}

#[test]
fn edge_use_classifier_distinguishes_all_outcomes() {
    assert_eq!(classify_edge_uses(0, false), EdgeUseClass::Boundary);
    assert_eq!(classify_edge_uses(1, false), EdgeUseClass::Boundary);
    assert_eq!(classify_edge_uses(2, true), EdgeUseClass::Paired);
    assert_eq!(classify_edge_uses(2, false), EdgeUseClass::SameDirection);
    assert_eq!(classify_edge_uses(3, false), EdgeUseClass::Overused);
    assert_eq!(classify_edge_uses(3, true), EdgeUseClass::Overused);
}

/// The parallel path must report what the full validator would, or decline.
#[test]
fn clean_path_agrees_with_the_full_validator() {
    let mut state = 7u64;
    let mut below = |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % n
    };
    let mut points = fib_sphere(200);
    points.push(points[17]);
    // The second diagram has a vertex at each pole with a hundred corners.
    let ring = |i: usize| {
        let a = i as f32 / 100.0 * std::f32::consts::TAU;
        [a.cos(), a.sin(), 0.0]
    };
    let mut ring: Vec<[f32; 3]> = (0..100).map(ring).collect();
    ring.push(ring[17]);
    let same = |d: &SphericalVoronoi| {
        let (clean, full) = (fast::validate_clean(d), validate_impl(d));
        assert_eq!(clean.is_some(), full.is_strictly_valid(), "{full}");
        if let Some(clean) = clean {
            assert_eq!(format!("{clean:?}"), format!("{full:?}"));
        }
        full.is_strictly_valid()
    };
    let good = [points, ring].map(|points| crate::compute(&points).unwrap());
    assert!(good.iter().all(same));
    let mut broken = 0;
    for case in 0..4_000 {
        let good = &good[case % 2];
        let generators: Vec<Vec3> = good
            .generators()
            .iter()
            .map(|p| p.to_array().into())
            .collect();
        let mut vertices: Vec<Vec3> = good
            .vertices()
            .iter()
            .map(|p| p.to_array().into())
            .collect();
        let mut cells: Vec<_> = (0..good.num_cells())
            .map(|i| {
                let len = good.cell(i).len() as u16;
                crate::diagram::VoronoiCell::new(good.cell_start(i), len)
            })
            .collect();
        let mut indices = good.cell_indices_raw().to_vec();
        let mut welds = good.weld_map().unwrap().to_vec();
        for _ in 0..1 + case % 3 {
            let (i, j) = (below(indices.len()), below(indices.len()));
            let (c, d) = (below(cells.len()), below(cells.len()));
            match below(8) {
                0 => indices[i] = indices[j],
                1 => indices.swap(i, j),
                2 => cells[c] = cells[d],
                3 => {
                    let start = cells[c].vertex_start();
                    indices[start..start + cells[c].vertex_count()].reverse();
                }
                4 => vertices[below(400) % good.num_vertices()] = vertices[0],
                5 => vertices.push(Vec3::X),
                6 => welds[c] = d as u32,
                _ => {
                    let len = cells[c].vertex_count() as u16;
                    cells[c] =
                        crate::diagram::VoronoiCell::new(cells[c].vertex_start() as u32, len - 1);
                }
            }
        }
        let diagram =
            SphericalVoronoi::from_raw_parts(generators, vertices, cells, indices, Some(welds));
        broken += usize::from(!same(&diagram));
    }
    assert!((2_000..4_000).contains(&broken), "{broken}");
}
