//! The compute pipeline: canonicalize, merge near-coincident generators, build
//! the diagram, and resolve edges that round to zero length.

mod coplanar;
pub(crate) mod output_resolution;
mod union_find;
mod weld;

use glam::Vec3;

use crate::diagram::VoronoiCell;
use crate::tiled;
use crate::timing::{Timer, TimingBuilder};
use crate::{
    CellKillingPolicy, ComputeOutput, ComputeReport, DegenerateMode, DegenerateReport,
    LocalRebuildMode, LocalRebuildStatus, PreprocessMode, PreprocessReport, VoronoiConfig,
};
use coplanar::maybe_perturb_coplanar;
use output_resolution::PositiveResolutionReport;
use weld::MergeResult;

/// More close pairs than this are an input error rather than something to weld.
const MAX_WELD_PAIRS: usize = 1 << 20;

/// Everything the entry points need from a finished build.
struct PipelineState {
    points: Vec<Vec3>,
    merge: Option<MergeResult>,
    preprocess_report: PreprocessReport,
    vertices: Vec<Vec3>,
    cells: Vec<VoronoiCell>,
    cell_indices: Vec<u32>,
    output_resolution: crate::OutputResolutionReport,
    positive_resolution: Option<PositiveResolutionReport>,
    cell_killing_generators: Vec<usize>,
    tb: TimingBuilder,
}

struct ResolutionView<'a> {
    vertices: &'a [Vec3],
    corners: &'a [[u32; 3]],
    cells: &'a [VoronoiCell],
    cell_indices: &'a [u32],
}

struct PositiveResolutionCover {
    candidates: Vec<(f64, u32, u32)>,
    component_cells: Vec<usize>,
    certificate_cells: Vec<usize>,
}

fn positive_resolution_cover(
    view: ResolutionView<'_>,
    discovery_cells: Vec<usize>,
    threshold: f64,
) -> Result<PositiveResolutionCover, crate::VoronoiError> {
    let candidates = output_resolution::collect_positive_edges_in_cells(
        view.vertices,
        view.cells,
        view.cell_indices,
        &discovery_cells,
        threshold * threshold,
    )?;
    if candidates.is_empty() {
        return Ok(PositiveResolutionCover {
            candidates,
            component_cells: discovery_cells.clone(),
            certificate_cells: discovery_cells,
        });
    }

    let mut component_cells = discovery_cells;
    let mut complete = true;
    for &(_, a, b) in &candidates {
        for vertex in [a, b] {
            if let Some(key) = view.corners.get(vertex as usize) {
                component_cells.extend(key.map(|cell| cell as usize));
            } else {
                complete = false;
                break;
            }
        }
        if !complete {
            break;
        }
    }
    if !complete {
        let exhaustive: Vec<usize> = (0..view.cells.len()).collect();
        return Ok(PositiveResolutionCover {
            candidates,
            component_cells: exhaustive.clone(),
            certificate_cells: exhaustive,
        });
    }
    component_cells.sort_unstable();
    component_cells.dedup();

    let mut certificate_cells = component_cells.clone();
    for &cell_idx in &component_cells {
        let cell = view.cells.get(cell_idx).ok_or_else(|| {
            crate::VoronoiError::ComputationFailed(format!(
                "positive resolution referenced out-of-range cell {cell_idx}"
            ))
        })?;
        let span = view
            .cell_indices
            .get(cell.vertex_start()..cell.vertex_start() + cell.vertex_count())
            .ok_or_else(|| {
                crate::VoronoiError::ComputationFailed(
                    "positive-resolution certificate cell span is out of range".into(),
                )
            })?;
        for &vertex in span {
            if let Some(key) = view.corners.get(vertex as usize) {
                certificate_cells.extend(key.map(|cell| cell as usize));
            } else {
                complete = false;
                break;
            }
        }
        if !complete {
            break;
        }
    }
    if !complete {
        certificate_cells = (0..view.cells.len()).collect();
    } else {
        certificate_cells.sort_unstable();
        certificate_cells.dedup();
    }
    Ok(PositiveResolutionCover {
        candidates,
        component_cells,
        certificate_cells,
    })
}

/// Takes `points` on success. On failure they stay, canonicalized if they were
/// usable, and with welded ones made equal if the rest lie on one circle.
fn run_core_pipeline(
    points: &mut Vec<Vec3>,
    preprocess_mode: PreprocessMode,
    positive_chord_threshold: Option<f32>,
    workspace: &mut tiled::Workspace,
) -> Result<PipelineState, crate::VoronoiError> {
    let mut tb = TimingBuilder::new();
    let t = Timer::start();
    validate_generator_capacity(points.len())?;
    validate_and_canonicalize_unit_points(points)?;
    validate_preprocess_mode(preprocess_mode)?;
    tb.set_input_validation(t.elapsed());

    let t = Timer::start();
    let sites: &[[f32; 3]] = bytemuck::cast_slice(points);
    let threshold = match preprocess_mode {
        PreprocessMode::Disabled => None,
        PreprocessMode::Weld => Some(crate::tolerances::weld_radius()),
        PreprocessMode::MergeWithin(threshold) => Some(threshold),
    };
    let mut merge = None;
    let mut resolve = |pairs: &[(u32, u32)]| {
        let result = MergeResult::from_pairs(pairs);
        let dropped = result.dropped().to_vec();
        merge = Some(result);
        dropped
    };
    let options = tiled::Options {
        merge: threshold.map(|threshold| tiled::Merge {
            threshold,
            max_pairs: MAX_WELD_PAIRS,
            resolve: &mut resolve,
        }),
        short: positive_chord_threshold.unwrap_or(0.0),
        corners: positive_chord_threshold.is_some(),
    };
    let built = tiled::compute(workspace, sites, options);
    let effective = merge
        .as_ref()
        .map_or(points.len(), |m| points.len() - m.dropped().len());
    let tiled::Diagram {
        vertices,
        cells,
        indices: mut cell_indices,
        corners,
        short,
    } = built.map_err(|e| {
        if let (tiled::Error::Coplanar, Some(merge)) = (&e, &merge) {
            // A retry must move welded generators together.
            for &twin in merge.dropped() {
                points[twin as usize] = points[merge.representative(twin) as usize];
            }
        }
        build_error(e, points, effective, threshold.is_some())
    })?;
    let mut cells = narrow_cells(cells)?;
    let vertices: Vec<Vec3> = bytemuck::cast_vec(vertices);
    tb.set_construction(t.elapsed());

    let t = Timer::start();
    let short: Vec<usize> = short.into_iter().map(|cell| cell as usize).collect();
    let candidates = zero_edges(&vertices, &cells, &cell_indices, &short)?;
    let touched = cells_at_edges(&candidates, &cells, &cell_indices, &short);
    let resolved = output_resolution::canonicalize_exact_zero_edges(
        &vertices,
        &mut cells,
        &mut cell_indices,
        candidates,
        &touched,
    )?;
    let positive_resolution = match positive_chord_threshold {
        // Simplification requires every zero edge to be gone; the caller
        // reports the generators that prevent it.
        Some(threshold) if resolved.report.exact_zero_edges_remaining == 0 => {
            let threshold = f64::from(threshold);
            let cover = positive_resolution_cover(
                ResolutionView {
                    vertices: &vertices,
                    corners: &corners,
                    cells: &cells,
                    cell_indices: &cell_indices,
                },
                short,
                threshold,
            )?;
            Some(output_resolution::simplify_positive_edges(
                &vertices,
                &mut cells,
                &mut cell_indices,
                cover.candidates,
                &cover.component_cells,
                &cover.certificate_cells,
                threshold,
                0,
            )?)
        }
        _ => None,
    };
    tb.set_resolution(t.elapsed());

    let preprocess_report = PreprocessReport {
        requested_mode: preprocess_mode,
        threshold_used: threshold,
        original_points: points.len(),
        effective_points: effective,
        num_merged: points.len() - effective,
    };
    Ok(PipelineState {
        points: std::mem::take(points),
        merge,
        preprocess_report,
        vertices,
        cells,
        cell_indices,
        output_resolution: resolved.report,
        positive_resolution,
        cell_killing_generators: resolved.cell_killing_generators,
        tb,
    })
}

/// Cells handled at a time when looking for zero-length edges.
const SHORT_CHUNK: usize = 2048;

/// The zero-length edges of the cells in `short`.
fn zero_edges(
    vertices: &[Vec3],
    cells: &[VoronoiCell],
    cell_indices: &[u32],
    short: &[usize],
) -> Result<Vec<(u32, u32)>, crate::VoronoiError> {
    #[cfg(not(feature = "parallel"))]
    use crate::serial::*;
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;
    let found = short
        .par_chunks(SHORT_CHUNK)
        .map(|short| {
            output_resolution::collect_zero_edges_in_cells(vertices, cells, cell_indices, short)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut edges = found.concat();
    edges.sort_unstable();
    edges.dedup();
    Ok(edges)
}

/// The cells in `short` that contain an end of one of `edges`.
fn cells_at_edges(
    edges: &[(u32, u32)],
    cells: &[VoronoiCell],
    cell_indices: &[u32],
    short: &[usize],
) -> Vec<usize> {
    #[cfg(not(feature = "parallel"))]
    use crate::serial::*;
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;
    if edges.is_empty() {
        return Vec::new();
    }
    let ends: rustc_hash::FxHashSet<u32> = edges.iter().flat_map(|&(a, b)| [a, b]).collect();
    let touches = |cell: &usize| {
        let cell = &cells[*cell];
        let span = cell.vertex_start()..cell.vertex_start() + cell.vertex_count();
        cell_indices[span].iter().any(|v| ends.contains(v))
    };
    let found: Vec<Vec<usize>> = short
        .par_chunks(SHORT_CHUNK)
        .map(|short| short.iter().copied().filter(touches).collect())
        .collect();
    found.concat()
}

fn narrow_cells(cells: Vec<(u32, u32)>) -> Result<Vec<VoronoiCell>, crate::VoronoiError> {
    #[cfg(not(feature = "parallel"))]
    use crate::serial::*;
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;
    cells
        .par_iter()
        .map(|&(start, len)| Some(VoronoiCell::new(start, u16::try_from(len).ok()?)))
        .collect::<Option<_>>()
        .ok_or_else(|| {
            crate::VoronoiError::RepresentationLimit(format!(
                "a cell has more than {} vertices",
                u16::MAX
            ))
        })
}

fn build_error(
    error: tiled::Error,
    points: &[Vec3],
    effective: usize,
    welded: bool,
) -> crate::VoronoiError {
    use crate::VoronoiError as E;
    match error {
        tiled::Error::TooFew => E::InsufficientPoints(effective),
        tiled::Error::NotUnit => E::InvalidInput {
            point_index: points
                .iter()
                .position(|p| (p.length_squared() - 1.0).abs() > 1e-4)
                .unwrap_or(0),
            message: "generators must be unit vectors".into(),
        },
        tiled::Error::TooManyPairs => E::DegenerateInput {
            coincident_pairs: MAX_WELD_PAIRS + 1,
            message: format!(
                "weld detection exceeded the pair budget of {MAX_WELD_PAIRS}; reduce the merge \
                 threshold or deduplicate the input"
            ),
        },
        tiled::Error::Coincident => coincident_error(points),
        tiled::Error::Coplanar if !welded && weld::count_duplicates(points) > 0 => {
            coincident_error(points)
        }
        tiled::Error::Coplanar => E::UnsupportedGeometry {
            generator_index: 0,
            message: "all generators lie on one circle".into(),
        },
        tiled::Error::Internal(message) => E::ComputationFailed(message.into()),
    }
}

/// Generators coincide or nearly so, which welding would have prevented.
fn coincident_error(points: &[Vec3]) -> crate::VoronoiError {
    let count = weld::count_duplicates(points);
    let what = if count > 0 {
        format!("{count} generators repeat an earlier one")
    } else {
        "some generators are too close together to tell apart".into()
    };
    crate::VoronoiError::DegenerateInput {
        coincident_pairs: count.max(1),
        message: format!(
            "{what}; enable welding (PreprocessMode::Weld, the default) or merge these points"
        ),
    }
}

fn enforce_cell_killing_policy(
    state: &PipelineState,
    policy: CellKillingPolicy,
) -> Result<(), crate::VoronoiError> {
    if state.cell_killing_generators.is_empty() {
        return Ok(());
    }

    match policy {
        CellKillingPolicy::Preserve => return Ok(()),
        CellKillingPolicy::Error => {}
    }

    let generator_indices = if let Some(merge) = &state.merge {
        (0..state.points.len())
            .filter(|&original| {
                let effective = merge.effective(original as u32) as usize;
                let killed = &state.cell_killing_generators;
                killed.binary_search(&effective).is_ok()
            })
            .collect()
    } else {
        state.cell_killing_generators.clone()
    };

    Err(crate::VoronoiError::CellEliminationRequired {
        generator_indices,
        remaining_exact_zero_edges: state.output_resolution.exact_zero_edges_remaining,
    })
}

fn validate_preprocess_mode(mode: PreprocessMode) -> Result<(), crate::VoronoiError> {
    let PreprocessMode::MergeWithin(threshold) = mode else {
        return Ok(());
    };
    if !threshold.is_finite() || threshold <= 0.0 || threshold * threshold == 0.0 {
        return Err(crate::VoronoiError::InvalidConfiguration(format!(
            "MergeWithin threshold must be finite, positive, and large enough for its squared f32 distance to be nonzero; got {threshold:?}"
        )));
    }
    Ok(())
}

impl PipelineState {
    /// Expand to one cell per input point, sharing the cells of merged ones.
    fn into_diagram(self) -> (crate::SphericalVoronoi, TimingBuilder) {
        let mut tb = self.tb;
        let t = Timer::start();
        let (cells, cell_indices, weld_map) = remap_cells_to_original_indices(
            &self.points,
            self.merge.as_ref(),
            self.cells,
            self.cell_indices,
        );
        let diagram = crate::SphericalVoronoi::from_raw_parts(
            self.points,
            self.vertices,
            cells,
            cell_indices,
            weld_map,
        );
        tb.set_output_remap(t.elapsed());
        (diagram, tb)
    }
}

/// Run `attempt` once and — when the config opts into
/// `DegenerateMode::PerturbCoplanar` — retry a certified affine-circle or
/// conservatively detected full-great-circle failure once on perturbed points.
/// `attempt` receives `perturbation_applied`, and leaves the points in place
/// when construction fails.
fn with_coplanar_perturb_retry<T>(
    mut points: Vec<Vec3>,
    degenerate_mode: DegenerateMode,
    mut attempt: impl FnMut(&mut Vec<Vec3>, bool) -> Result<T, crate::VoronoiError>,
) -> Result<T, crate::VoronoiError> {
    match attempt(&mut points, false) {
        Err(err) if matches!(degenerate_mode, DegenerateMode::PerturbCoplanar) => {
            match maybe_perturb_coplanar(&points, &err) {
                Some(mut perturbed) => attempt(&mut perturbed, true),
                None => Err(err),
            }
        }
        result => result,
    }
}

pub(crate) fn compute(
    points: Vec<Vec3>,
    config: &VoronoiConfig,
) -> Result<crate::SphericalVoronoi, crate::VoronoiError> {
    compute_in(points, config, &mut tiled::Workspace::one_shot())
}

pub(crate) fn compute_in(
    points: Vec<Vec3>,
    config: &VoronoiConfig,
    workspace: &mut tiled::Workspace,
) -> Result<crate::SphericalVoronoi, crate::VoronoiError> {
    with_coplanar_perturb_retry(points, config.degenerate_mode, |points, _| {
        let state = run_core_pipeline(points, config.preprocess_mode, None, workspace)?;
        enforce_cell_killing_policy(&state, config.cell_killing_policy)?;
        let (diagram, mut tb) = state.into_diagram();
        let t = Timer::start();
        let verification = crate::validation::verify_sphere_if_enabled(&diagram);
        tb.set_output_validation(t.elapsed());
        tb.finish().report(diagram.num_cells());
        verification?;
        Ok(diagram)
    })
}

pub(crate) fn compute_with_report(
    points: Vec<Vec3>,
    config: &VoronoiConfig,
) -> Result<ComputeOutput, crate::VoronoiError> {
    report_core(points, config, config.cell_killing_policy, None).map(|(output, _)| output)
}

pub(crate) fn compute_simplified(
    points: Vec<Vec3>,
    config: &VoronoiConfig,
    threshold: f32,
) -> Result<(ComputeOutput, PositiveResolutionReport), crate::VoronoiError> {
    let (output, report) = report_core(points, config, CellKillingPolicy::Error, Some(threshold))?;
    let report = report.ok_or_else(|| {
        crate::VoronoiError::ComputationFailed(
            "construction-aware simplification did not produce a resolution report".into(),
        )
    })?;
    Ok((output, report))
}

fn report_core(
    points: Vec<Vec3>,
    config: &VoronoiConfig,
    cell_killing_policy: CellKillingPolicy,
    positive_chord_threshold: Option<f32>,
) -> Result<(ComputeOutput, Option<PositiveResolutionReport>), crate::VoronoiError> {
    let mut workspace = tiled::Workspace::one_shot();
    with_coplanar_perturb_retry(
        points,
        config.degenerate_mode,
        |points, perturbation_applied| {
            let mut state = run_core_pipeline(
                points,
                config.preprocess_mode,
                positive_chord_threshold,
                &mut workspace,
            )?;
            enforce_cell_killing_policy(&state, cell_killing_policy)?;
            let positive_resolution = state.positive_resolution.take();
            let preprocess = state.preprocess_report.clone();
            let output_resolution = state.output_resolution;
            let (diagram, mut tb) = state.into_diagram();
            let t = Timer::start();
            let validation = crate::validation::validate(&diagram);
            tb.set_output_validation(t.elapsed());
            tb.finish().report(diagram.num_cells());
            let report = ComputeReport {
                preprocess,
                degenerate: DegenerateReport {
                    requested_mode: config.degenerate_mode,
                    perturbation_applied,
                },
                validation,
                assembly_edge_mismatch_count: 0,
                local_rebuild: match config.local_rebuild_mode {
                    LocalRebuildMode::Disabled => LocalRebuildStatus::Disabled,
                    LocalRebuildMode::Hull3d => LocalRebuildStatus::NotTriggered,
                },
                output_resolution,
                residual_unpaired_edges: Vec::new(),
                residual_reconciliation_pairs: Vec::new(),
                reconciliation_edge_pairs: Vec::new(),
            };
            Ok((ComputeOutput { diagram, report }, positive_resolution))
        },
    )
}

fn validate_generator_capacity(num_points: usize) -> Result<(), crate::VoronoiError> {
    if u32::try_from(num_points).is_ok() {
        return Ok(());
    }
    Err(crate::VoronoiError::RepresentationLimit(format!(
        "generator count {} exceeds u32-backed index capacity",
        num_points
    )))
}

/// Canonicalize input points once at entry — f64-normalize and
/// round back to f32 — so every consumer sees identical bits per generator rather than
/// independently renormalizing. Out-of-band lengths (contract-violating
/// inputs) are left untouched to fail downstream instead of being turned into
/// NaNs here.
fn canonicalize_and_find_first_non_finite(points: &mut [Vec3]) -> Option<usize> {
    fn canonicalize_chunk(chunk: &mut [Vec3]) -> Option<usize> {
        let mut first_bad = None;
        for (i, p) in chunk.iter_mut().enumerate() {
            if !p.is_finite() {
                first_bad.get_or_insert(i);
                continue;
            }
            let v = glam::DVec3::new(p.x as f64, p.y as f64, p.z as f64);
            let len_sq = v.length_squared();
            if (0.25..=4.0).contains(&len_sq) {
                *p = crate::types::canonical_vec3_from_dvec3(v);
            }
        }
        first_bad
    }
    // Parallel chunks keep this required normalization pass off the default
    // build's serial critical path. See
    // docs/performance.md#source-pinned-performance-decisions.
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        const CHUNK: usize = 1 << 16;
        points
            .par_chunks_mut(CHUNK)
            .enumerate()
            .filter_map(|(chunk_idx, chunk)| {
                canonicalize_chunk(chunk).map(|i| chunk_idx * CHUNK + i)
            })
            .min()
    }
    #[cfg(not(feature = "parallel"))]
    canonicalize_chunk(points)
}

/// Reject non-finite generators while canonicalizing valid ones in the same
/// traversal. Invalid points are left untouched so the public error retains
/// the exact original component formatting; the minimum global index makes
/// the parallel result identical to the serial first-invalid result.
fn validate_and_canonicalize_unit_points(points: &mut [Vec3]) -> Result<(), crate::VoronoiError> {
    match canonicalize_and_find_first_non_finite(points) {
        None => Ok(()),
        Some(point_index) => Err(crate::VoronoiError::InvalidInput {
            point_index,
            message: format!(
                "point has a non-finite component: ({}, {}, {})",
                points[point_index].x, points[point_index].y, points[point_index].z
            ),
        }),
    }
}

/// Map effective cells back to original input indices.
///
/// Welded twins alias their canonical cell's `(start, len)` range in the
/// shared index buffer rather than receiving copied boundaries, and the weld
/// map records the canonical (smallest) original index per cell so consumers
/// and validation can account for shared cells explicitly.
fn remap_cells_to_original_indices(
    points: &[Vec3],
    merge_result: Option<&MergeResult>,
    eff_cells: Vec<VoronoiCell>,
    eff_cell_indices: Vec<u32>,
) -> (Vec<VoronoiCell>, Vec<u32>, Option<Vec<u32>>) {
    #[cfg(not(feature = "parallel"))]
    use crate::serial::*;
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;
    if let Some(merge) = merge_result {
        let originals = 0..points.len() as u32;
        let (new_cells, weld_map) = originals
            .into_par_iter()
            .with_min_len(1 << 14)
            .map(|i| {
                (
                    eff_cells[merge.effective(i) as usize],
                    merge.representative(i),
                )
            })
            .unzip();
        (new_cells, eff_cell_indices, Some(weld_map))
    } else {
        (eff_cells, eff_cell_indices, None)
    }
}

#[cfg(test)]
mod tests;
