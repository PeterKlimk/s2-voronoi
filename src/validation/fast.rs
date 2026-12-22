//! Parallel validation of diagrams that have nothing wrong with them.

use super::{owner_arc_class, vertex_is_on_sphere, ValidationReport, ANTIPODAL_DOT_EPS};
use crate::incidence::{chunks, Corner, Faces, Incidence, SharedSets, FEW};
#[cfg(not(feature = "parallel"))]
use crate::serial::*;
use crate::spherical_arc::OwnerArcClass;
use crate::SphericalVoronoi;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use rustc_hash::FxHashMap;

/// Counts that may be non-zero in a strictly valid diagram.
#[derive(Default)]
struct Notes {
    welded_twins: usize,
    corners: usize,
    few_positions: usize,
    orphans: usize,
    zero_length: usize,
    degree_three: usize,
    /// Unions that joined two components.
    joined: usize,
}

/// Check all chunks and add up their notes, unless one has a defect.
fn check(
    chunks: impl Iterator<Item = std::ops::Range<usize>>,
    one: impl Fn(usize, &mut Notes) -> Option<()> + Sync,
) -> Option<Notes> {
    let chunks: Vec<_> = chunks.collect();
    let parts: Vec<Option<Notes>> = chunks
        .into_par_iter()
        .map(|mut chunk| {
            let mut notes = Notes::default();
            chunk.try_for_each(|i| one(i, &mut notes))?;
            Some(notes)
        })
        .collect();
    let mut sum = Notes::default();
    for part in parts {
        let part = part?;
        sum.welded_twins += part.welded_twins;
        sum.corners += part.corners;
        sum.few_positions += part.few_positions;
        sum.orphans += part.orphans;
        sum.zero_length += part.zero_length;
        sum.degree_three += part.degree_three;
        sum.joined += part.joined;
    }
    Some(sum)
}

fn ensure(ok: bool) -> Option<()> {
    ok.then_some(())
}

/// The report of a strictly valid diagram, or `None` if anything is wrong or
/// unusual enough to leave to the full validator, which says what.
pub(super) fn validate_clean(diagram: &SphericalVoronoi) -> Option<ValidationReport> {
    let (num_cells, num_vertices) = (diagram.num_cells(), diagram.num_vertices());
    let vertices = diagram.vertices();
    let indices = diagram.cell_indices_raw();

    let welds = check(chunks(num_cells), |cell, notes| {
        let canonical = diagram.canonical_cell_index(cell);
        if canonical != cell {
            notes.welded_twins += 1;
            ensure(diagram.get_canonical_cell_index(canonical)? == canonical)?;
            ensure(diagram.cell(cell).vertex_indices == diagram.cell(canonical).vertex_indices)?;
        }
        Some(())
    })?;
    let faces = Faces::new(
        num_cells,
        indices.len(),
        |i| (diagram.cell_start(i), diagram.cell(i).len() as u16),
        |i| diagram.canonical_cell_index(i) == i,
    );
    // This also checks that all references are valid.
    let corners = Incidence::new(&faces, indices, num_vertices)?;
    let boundary = |face: u32| &indices[faces.span(face)];

    let cells = check(chunks(faces.len()), |face, notes| {
        let face = face as u32;
        let ids = boundary(face);
        ensure(ids.len() >= 3)?;
        notes.corners += ids.len();
        ensure(distinct(ids))?;

        let at = |k: usize| vertices[ids[k] as usize];
        let second = (1..ids.len()).find(|&k| at(k) != at(0));
        let third =
            second.and_then(|s| (s + 1..ids.len()).find(|&k| at(k) != at(0) && at(k) != at(s)));
        notes.few_positions += usize::from(third.is_none());

        // A cell with the same vertices would meet this one at all of them. In a
        // valid diagram no two cells, let alone many, meet at three such
        // vertices with many corners.
        let meeting = ids.iter().map(|&v| corners.at(v as usize));
        let meeting = meeting.min_by_key(|here| here.len())?;
        ensure(meeting.len() <= FEW)?;
        for c in meeting {
            let other = boundary(c.face);
            let same = c.face != face
                && other.len() == ids.len()
                && ids[1..].iter().all(|v| other.contains(v));
            ensure(!same)?;
        }
        Some(())
    })?;

    let sets = SharedSets::new(faces.len());
    let meets = check(chunks(num_vertices), |v, notes| {
        let position = vertices[v];
        ensure(vertex_is_on_sphere(
            position.x(),
            position.y(),
            position.z(),
        ))?;
        let here = corners.at(v);
        match here.len() {
            0 => notes.orphans += 1,
            1 | 2 => return None,
            3 => notes.degree_three += 1,
            _ => {}
        }
        // With many corners, look them up by the vertex before.
        let mut before: FxHashMap<u32, &Corner> = FxHashMap::default();
        if here.len() > FEW {
            for c in here {
                ensure(before.insert(c.prev, c).is_none())?;
            }
            let mut after: Vec<u32> = here.iter().map(|c| c.next).collect();
            after.sort_unstable();
            ensure(after.windows(2).all(|w| w[0] != w[1]))?;
        }
        for corner in here {
            // The edge to `next` must be used once in each direction. No cell
            // visits a vertex twice, so the two uses are by different cells.
            let mut across = before.get(&corner.next).copied();
            let scan = if here.len() > FEW { &[] } else { here };
            for c in scan {
                ensure(c.next != corner.next || c.face == corner.face)?;
                if c.prev == corner.next {
                    ensure(across.is_none())?;
                    across = Some(c);
                }
            }
            let across = across?;
            // Each edge is seen from both ends.
            if (v as u32) < corner.next {
                notes.joined += usize::from(sets.union(corner.face, across.face));
                let end = vertices[corner.next as usize];
                notes.zero_length += usize::from(end == position);
                if position.dot(end) <= -1.0 + ANTIPODAL_DOT_EPS {
                    let (a, b) = (faces.cell(corner.face), faces.cell(across.face));
                    let vec = |p: crate::SpherePoint| glam::Vec3::from_array(p.to_array());
                    let class = owner_arc_class(
                        vec(position),
                        vec(end),
                        vec(diagram.generator(a.min(b) as usize)),
                        vec(diagram.generator(a.max(b) as usize)),
                    );
                    ensure(!matches!(
                        class,
                        OwnerArcClass::ExactPi | OwnerArcClass::Invalid
                    ))?;
                }
            }
        }
        Some(())
    })?;

    let num_edges = cells.corners / 2;
    let used_vertices = num_vertices - meets.orphans;
    ensure(meets.joined + 1 == faces.len())?;
    ensure(used_vertices + faces.len() == num_edges + 2)?;
    let degree_four = used_vertices - meets.degree_three;
    Some(ValidationReport {
        num_cells,
        num_vertices,
        used_vertices,
        num_edges,
        euler_characteristic: 2,
        connected_components: 1,
        degenerate_cells: 0,
        cells_with_fewer_than_three_stored_positions: cells.few_positions,
        cells_with_duplicate_vertices: 0,
        cells_with_invalid_references: 0,
        invalid_vertex_references: 0,
        duplicate_cells_count: 0,
        unique_cells: faces.len(),
        welded_twin_cells: welds.welded_twins,
        weld_map_issues: 0,
        total_cell_vertices: cells.corners,
        vertices_off_sphere: 0,
        orphan_vertices: meets.orphans,
        low_incidence_vertices: 0,
        degree_counts: [meets.orphans, 0, 0, meets.degree_three, degree_four],
        self_loop_edges: 0,
        zero_length_edges: meets.zero_length,
        antipodal_edges: 0,
        boundary_edges: 0,
        overused_edges: 0,
        same_direction_edge_pairs: 0,
    })
}

/// Whether no id repeats.
fn distinct(ids: &[u32]) -> bool {
    if ids.len() <= 32 {
        (1..ids.len()).all(|k| !ids[..k].contains(&ids[k]))
    } else {
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        sorted.windows(2).all(|w| w[0] != w[1])
    }
}
