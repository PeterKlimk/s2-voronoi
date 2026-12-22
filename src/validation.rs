//! Strict validation for spherical Voronoi diagrams.
//!
//! This module checks whether a diagram is a coherent S2 subdivision and whether
//! exact representation invariants hold. It intentionally does not try to score
//! approximate Voronoi fidelity or generic-position heuristics.

mod diagram;
mod fast;

use crate::SphericalVoronoi;

use diagram::validate_impl;

use crate::tolerances::{ANTIPODAL_DOT_EPS, VERTEX_ON_SPHERE_EPS};

#[inline]
fn vertex_is_on_sphere(x: f32, y: f32, z: f32) -> bool {
    let len_sq = x * x + y * y + z * z;
    len_sq.is_finite() && (len_sq - 1.0).abs() <= VERTEX_ON_SPHERE_EPS
}

/// Detailed validation report for a spherical Voronoi diagram.
///
/// Stability: [`ValidationReport::is_strictly_valid`] is the authoritative
/// verdict and the stable contract. The individual counters expose the
/// defect taxonomy used by telemetry and tests; new fields may be added
/// in minor releases (the struct is `#[non_exhaustive]`). Human-readable
/// output ([`ValidationReport::headline`] and issue strings) is diagnostic
/// only — its wording is not stable.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ValidationReport {
    /// Number of cells (faces) in the diagram.
    pub num_cells: usize,
    /// Number of stored vertices in the diagram.
    pub num_vertices: usize,
    /// Number of referenced (non-orphan) vertices.
    pub used_vertices: usize,
    /// Number of undirected edges in the cell-boundary graph.
    pub num_edges: usize,

    /// Euler characteristic V - E + F using referenced vertices and all cells.
    pub euler_characteristic: i32,
    /// Number of connected components in the cell adjacency graph.
    pub connected_components: usize,

    /// Number of cells with fewer than 3 distinct vertices.
    pub degenerate_cells: usize,
    /// Number of canonical cells whose referenced vertices occupy fewer than
    /// three distinct exact stored directions.
    ///
    /// This is representation telemetry rather than an abstract-topology
    /// defect: `Preserve` may intentionally retain such geometry when fixed
    /// output precision cannot represent every effective cell injectively.
    pub cells_with_fewer_than_three_stored_positions: usize,
    /// Number of cells with duplicate vertex indices in the boundary cycle.
    pub cells_with_duplicate_vertices: usize,
    /// Number of cells that reference at least one out-of-range vertex index.
    pub cells_with_invalid_references: usize,
    /// Total number of out-of-range vertex references across all cells.
    pub invalid_vertex_references: usize,
    /// Number of duplicate cells (identical sorted boundary signatures) among
    /// canonical cells. Welded twins are accounted separately and are not
    /// duplicates.
    pub duplicate_cells_count: usize,
    /// Number of topologically unique cells.
    pub unique_cells: usize,
    /// Number of cells that are welded twins aliasing a canonical cell.
    /// Informational: welded twins are part of the documented coincident-input
    /// contract, not a defect.
    pub welded_twin_cells: usize,
    /// Number of weld-map inconsistencies (twin not aliasing its canonical
    /// cell's boundary, or canonical index not itself canonical).
    pub weld_map_issues: usize,

    /// Sum of raw cell boundary lengths.
    pub total_cell_vertices: usize,

    /// Number of stored vertices not on the unit sphere within tolerance.
    pub vertices_off_sphere: usize,
    /// Number of vertices that are referenced by no cells.
    ///
    /// Representation note, not a defect: contracting zero-length edges may leave
    /// unreferenced vertices behind rather than paying a compaction pass (they do not
    /// participate in the subdivision and the Euler count ignores them). Use
    /// [`crate::SphericalVoronoi::compact_vertices`] to remove them.
    pub orphan_vertices: usize,
    /// Number of referenced vertices with degree 1 or 2.
    pub low_incidence_vertices: usize,
    /// Vertex incidence histogram: [d0, d1, d2, d3, d4+].
    pub degree_counts: [usize; 5],

    /// Number of self-loop edges `(v, v)` in cell boundary cycles.
    pub self_loop_edges: usize,
    /// Number of undirected edges whose distinct endpoint ids have exactly
    /// equal stored directions. This is representation telemetry rather than
    /// an abstract-topology defect.
    pub zero_length_edges: usize,
    /// Number of edges that are exactly antipodal or whose near-pi arc cannot
    /// be reconciled with the bisector plane of its two owning generators.
    pub antipodal_edges: usize,
    /// Number of undirected edges referenced by fewer than 2 directed edges.
    pub boundary_edges: usize,
    /// Number of undirected edges referenced by more than 2 directed edges.
    pub overused_edges: usize,
    /// Number of undirected edges whose two directed uses do not appear with opposite orientation.
    pub same_direction_edge_pairs: usize,
}

impl ValidationReport {
    /// Returns true when the diagram is a coherent S2 subdivision and all exact
    /// representation invariants hold.
    pub fn is_strictly_valid(&self) -> bool {
        self.subdivision_issues().is_empty() && self.invariant_issues().is_empty()
    }

    /// Human-readable subdivision failures.
    pub fn subdivision_issues(&self) -> Vec<String> {
        let mut issues = Vec::new();

        if self.degenerate_cells > 0 {
            issues.push(format!("{} degenerate cells", self.degenerate_cells));
        }
        if self.cells_with_duplicate_vertices > 0 {
            issues.push(format!(
                "{} cells with duplicate boundary vertices",
                self.cells_with_duplicate_vertices
            ));
        }
        if self.duplicate_cells_count > 0 {
            issues.push(format!(
                "{} duplicate cells ({} unique of {})",
                self.duplicate_cells_count, self.unique_cells, self.num_cells
            ));
        }
        if self.boundary_edges > 0 {
            issues.push(format!("{} unpaired edges", self.boundary_edges));
        }
        if self.overused_edges > 0 {
            issues.push(format!("{} overused edges", self.overused_edges));
        }
        if self.same_direction_edge_pairs > 0 {
            issues.push(format!(
                "{} edges reused with the same orientation",
                self.same_direction_edge_pairs
            ));
        }
        if self.low_incidence_vertices > 0 {
            let [_d0, d1, d2, _d3, _d4p] = self.degree_counts;
            let mut parts = Vec::new();
            if d1 > 0 {
                parts.push(format!("d1:{}", d1));
            }
            if d2 > 0 {
                parts.push(format!("d2:{}", d2));
            }
            issues.push(format!(
                "{} low-incidence vertices ({})",
                self.low_incidence_vertices,
                parts.join(", ")
            ));
        }
        if self.connected_components != 1 {
            issues.push(format!(
                "{} connected components",
                self.connected_components
            ));
        }
        if self.euler_characteristic != 2 {
            issues.push(format!("Euler={} (expected 2)", self.euler_characteristic));
        }

        issues
    }

    /// Human-readable exact-invariant failures.
    pub fn invariant_issues(&self) -> Vec<String> {
        let mut issues = Vec::new();

        if self.cells_with_invalid_references > 0 {
            issues.push(format!(
                "{} invalid vertex references across {} cells",
                self.invalid_vertex_references, self.cells_with_invalid_references
            ));
        }
        if self.vertices_off_sphere > 0 {
            issues.push(format!("{} vertices off sphere", self.vertices_off_sphere));
        }
        if self.self_loop_edges > 0 {
            issues.push(format!("{} self-loop edges", self.self_loop_edges));
        }
        if self.antipodal_edges > 0 {
            issues.push(format!("{} antipodal edges", self.antipodal_edges));
        }
        if self.weld_map_issues > 0 {
            issues.push(format!("{} weld-map inconsistencies", self.weld_map_issues));
        }

        issues
    }

    /// Representation notes: properties of the stored representation that are
    /// part of the documented contract rather than defects.
    pub fn representation_notes(&self) -> Vec<String> {
        let mut notes = Vec::new();

        if self.orphan_vertices > 0 {
            notes.push(format!("{} orphan vertices", self.orphan_vertices));
        }
        if self.welded_twin_cells > 0 {
            notes.push(format!("{} welded twins", self.welded_twin_cells));
        }
        if self.zero_length_edges > 0 {
            notes.push(format!("{} zero-length edges", self.zero_length_edges));
        }
        if self.cells_with_fewer_than_three_stored_positions > 0 {
            notes.push(format!(
                "{} cells with fewer than three stored positions",
                self.cells_with_fewer_than_three_stored_positions
            ));
        }

        notes
    }

    /// Single-line headline for logs and debug output.
    pub fn headline(&self) -> String {
        let notes = self.representation_notes();
        let notes_suffix = if notes.is_empty() {
            String::new()
        } else {
            format!(" (notes: {})", notes.join(", "))
        };

        if self.is_strictly_valid() {
            return format!("Strictly valid{notes_suffix}");
        }

        let subdivision = self.subdivision_issues();
        let invariants = self.invariant_issues();
        let mut parts = Vec::new();

        if !subdivision.is_empty() {
            parts.push(format!("subdivision: {}", subdivision.join(", ")));
        }
        if !invariants.is_empty() {
            parts.push(format!("invariants: {}", invariants.join(", ")));
        }

        format!("{}{notes_suffix}", parts.join("; "))
    }
}

impl std::fmt::Display for ValidationReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ValidationReport {{ V={}, used_V={}, E={}, F={}, components={}, euler={}, {} }}",
            self.num_vertices,
            self.used_vertices,
            self.num_edges,
            self.num_cells,
            self.connected_components,
            self.euler_characteristic,
            self.headline()
        )
    }
}

#[derive(Debug, Clone, Default)]
struct EdgeStat {
    forward: usize,
    reverse: usize,
    cells: Vec<usize>,
}

const INLINE_CELL_SIGNATURE_VERTS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum CellSignature {
    Inline {
        len: u8,
        vertices: [u32; INLINE_CELL_SIGNATURE_VERTS],
    },
    Heap(Vec<u32>),
}

fn cell_signature(vertices: &[u32]) -> Option<CellSignature> {
    if vertices.is_empty() {
        return None;
    }
    if vertices.len() <= INLINE_CELL_SIGNATURE_VERTS {
        let mut out = [0u32; INLINE_CELL_SIGNATURE_VERTS];
        out[..vertices.len()].copy_from_slice(vertices);
        out[..vertices.len()].sort_unstable();
        Some(CellSignature::Inline {
            len: vertices.len() as u8,
            vertices: out,
        })
    } else {
        let mut out = vertices.to_vec();
        out.sort_unstable();
        Some(CellSignature::Heap(out))
    }
}

const INLINE_CELL_VERTEX_IDS: usize = 64;

/// Distinct valid vertex ids observed in one cell.
///
/// Ordinary cells stay entirely on the stack; unusually high-degree cells use
/// one capacity-sized spill allocation. All sphere validators share this exact
/// duplicate definition while retaining their distinct traversal policies.
struct CellVertexIds {
    inline: [u32; INLINE_CELL_VERTEX_IDS],
    inline_len: usize,
    spill: Vec<u32>,
    use_spill: bool,
}

impl CellVertexIds {
    #[inline]
    fn new(expected_len: usize) -> Self {
        let use_spill = expected_len > INLINE_CELL_VERTEX_IDS;
        Self {
            inline: [0; INLINE_CELL_VERTEX_IDS],
            inline_len: 0,
            spill: if use_spill {
                Vec::with_capacity(expected_len)
            } else {
                Vec::new()
            },
            use_spill,
        }
    }

    /// Insert `vertex`, returning false when it was already present.
    #[inline]
    fn insert(&mut self, vertex: u32) -> bool {
        if self.use_spill {
            if self.spill.contains(&vertex) {
                false
            } else {
                self.spill.push(vertex);
                true
            }
        } else if self.inline[..self.inline_len].contains(&vertex) {
            false
        } else {
            self.inline[self.inline_len] = vertex;
            self.inline_len += 1;
            true
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        if self.use_spill {
            &self.spill
        } else {
            &self.inline[..self.inline_len]
        }
    }
}

#[derive(Debug, Clone)]
struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, x: usize) -> usize {
        let parent = self.parent[x];
        if parent != x {
            let root = self.find(parent);
            self.parent[x] = root;
        }
        self.parent[x]
    }

    fn union(&mut self, a: usize, b: usize) {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra;
        if self.rank[ra] == self.rank[rb] {
            self.rank[ra] += 1;
        }
    }
}

/// Validate whether a diagram is a coherent S2 subdivision plus exact
/// representation invariants.
///
/// This intentionally excludes approximate Voronoi-fidelity or generic-position
/// heuristics.
pub fn validate(diagram: &SphericalVoronoi) -> ValidationReport {
    fast::validate_clean(diagram).unwrap_or_else(|| validate_impl(diagram))
}

/// Opt-in post-build verification gate (env `VORONOI_MESH_VERIFY=1`).
///
/// The full topological validator is O(E) and is skipped by the plain
/// `compute` path for speed (the report-returning
/// entry points already validate unconditionally). Enabling this runs the validator after
/// every build and turns any strict-validity failure into an error —
/// belt-and-braces for callers who want output validity machine-checked
/// regardless of cost.
pub(crate) fn verify_enabled() -> bool {
    matches!(std::env::var("VORONOI_MESH_VERIFY"), Ok(v) if v == "1")
}

/// Run the sphere validator and map a strict-validity failure to an error
/// when [`verify_enabled`]. No-op otherwise.
pub(crate) fn verify_sphere_if_enabled(
    diagram: &SphericalVoronoi,
) -> Result<(), crate::VoronoiError> {
    if !verify_enabled() {
        return Ok(());
    }
    let report = validate(diagram);
    if report.is_strictly_valid() {
        return Ok(());
    }
    let mut issues = report.subdivision_issues();
    issues.extend(report.invariant_issues());
    Err(crate::VoronoiError::ComputationFailed(format!(
        "VORONOI_MESH_VERIFY: returned diagram failed strict validation: {}",
        issues.join("; ")
    )))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EdgeUseClass {
    Paired,
    Boundary,
    Overused,
    SameDirection,
}

#[inline]
const fn classify_edge_uses(total: usize, opposite_pair: bool) -> EdgeUseClass {
    match total {
        0 | 1 => EdgeUseClass::Boundary,
        2 if opposite_pair => EdgeUseClass::Paired,
        2 => EdgeUseClass::SameDirection,
        _ => EdgeUseClass::Overused,
    }
}

#[inline]
fn edge_key(lo: u32, hi: u32) -> u64 {
    ((lo as u64) << 32) | hi as u64
}

#[inline]
fn edge_vertices(key: u64) -> (usize, usize) {
    ((key >> 32) as usize, key as u32 as usize)
}

#[inline]
fn owner_arc_class(
    start: glam::Vec3,
    end: glam::Vec3,
    owner: glam::Vec3,
    neighbor: glam::Vec3,
) -> crate::spherical_arc::OwnerArcClass {
    crate::spherical_arc::classify_owner_arc(start, end, owner, neighbor, ANTIPODAL_DOT_EPS)
}

#[cfg(test)]
mod verify_gate_tests;
