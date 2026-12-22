# Changelog

## 0.1.0 (unreleased)

Initial release.

- Replaced the kNN clipping engine with a tiled convex hull that shares vertices exactly, so there
  is no reconciliation or local rebuilding. `LocalRebuildMode`, `LocalRebuildStatus`, their
  uses in `VoronoiConfig` and `ComputeReport`, the mismatch and residual fields of `ComputeReport`
  and `has_output_residuals` are gone; use `report.validation` instead. Vertex order differs. Real edges
  shorter than about 1e-6 that used to be collapsed are now kept. The `telemetry`, `microbench` and
  `simd_scalar` features and the `VORONOI_MESH_BIN_COUNT` and `VORONOI_MESH_GRID_DENSITY` knobs are
  gone. The old engine is the git tag `archive/knn-clipping-engine`; entries below that describe its
  internals are history.

- `validate`, `build_adjacency`, `delaunay_triangles` and `lloyd_step` run in parallel and take a
  fraction of the time. Results are the same, except that `lloyd_step` and `cell_centroid` can
  differ in the last f32 digit. The `VORONOI_MESH_VERIFY_TRACE` knob is gone.

- Hemispheres with many sites exactly on their rim no longer fail with "tiles disagree on a facet",
  nor take quadratic time.

- Inputs that lie on one circle once repeated points are welded are perturbed like other such inputs,
  instead of being refused.

- Hardened the geometric certificates used by polar chart termination and the
  cube-grid kNN unseen bound; adversarial differential tests now check both
  against exhaustive reference calculations. Rank-2 failure classification is
  linear rather than accidentally all-pairs on million-point error paths.
- Defect-driven local rebuilding now reconciles rebuilt-cell winding combinatorially,
  anchored to the unmodified rim, instead of trusting rounded microscopic
  vertex geometry. The former mega 1M seed-1 gate rejection is rebuilt to a
  strict subdivision.
- A gnomonic `ClippedAway` result can hand off to spherical constraint replay.
  The cold fallback keeps normalized bisectors and polygon vertices in f64,
  resumes the nearest-neighbor stream, and rounds only final stored positions.
  This resolves former dense-cap and mega defects before post-assembly reconciliation
  without changing clean-path performance.
- Edge-reconciliation observability and coverage: `ComputeReport` reports mismatch counts and
  unresolved generator pairs, while a deterministic net (`tests/edge_reconciliation.rs`) pins a
  real 2M-scale defect site down to a ~1.7k-point fixture and exercises the in-bin and cross-bin
  detection/reconciliation paths, asserting strict output validity (see engineering-findings #13).
  The temporary detector-origin taxonomy and duplicated read-only telemetry used during the audit
  were retired before release; assembly now passes compact edge-key records directly to reconciliation.
- Micro-optimization batch from a screened 17-branch matrix:
  paired-proven stack (~-36ms total
  at 500k ST, -120ms cell construction at 2M) plus eight prior-better
  merges (allocation removal in the frontier cache, integer-compare
  OrdF32 with the -0.0/NaN Eq/Ord fix, fixed-size SIMD chunk types,
  invariant-load hoists, a sqrt-free projection bound).
- Fixed an input-reachable panic in the bitmask clipper: with a polygon at
  the full 64-vertex budget, a transition-mask shift overflowed and indexed
  past the vertex arrays (first reachable via cap-edge cells of a 1M-point
  clustered input). Such inputs now take the clean vertex-budget
  `ComputationFailed` path; regression-tested with a full 64-gon clip.
- Input canonicalization (P5 stage 0): sphere inputs are renormalized once
  at compute entry (f64-normalize, rounded back to f32) and the per-builder
  renormalization is gone, so every pipeline stage consumes identical bits
  per generator; the returned diagram's generators are the canonicalized
  points (within ~1 ulp of the input). The bisector construction now
  carries the exact two-sided chord compensation (free: one cached scale
  per cell). Effect: natural unresolved-edge defects at 2M dropped to zero
  across ten fuzz seeds (previously ~1 site per ~4 seeds) — the dominant
  source of cross-cell epsilon disagreements was the renormalization
  asymmetry. Note: inputs differing only radially (off-unit ulps) now
  collapse to the same generator at entry.
- The sphere weld is grid-integrated: the query grid is built on the raw
  points and doubles as the coincidence detector, and welds compact the
  grid's point arrays in place (bit-identical to a rebuild on the effective
  points) instead of paying a standalone quantized-key sort pass. At 2M
  points single-threaded the weld preprocess drops from ~378ms to ~45ms
  (paired interleaved A/B vs week-start: -7.6% median total at 2M, -7.2%
  at 500k, default mode).
  `MergeWithin` radii too large for grid adjacency fall back to the
  standalone detector. (`TIMING_KV` note: `knn_build_ms` now precedes
  `preprocess_ms` in pipeline order, and preprocess no longer includes any
  grid work.)
- Edge reconciliation is O(defects) instead of O(diagram): merges collect
  into a sparse union-find (no per-run O(V) init) and apply by patching only
  the cells that can reference a merged vertex (located via vertex-key
  triplets), in place. On a defect-bearing 2M single-threaded run reconciliation
  drops from ~382ms to ~0.06ms; the original full rebuild is retained as a
  differential oracle behind `VORONOI_MESH_RECONCILE_REBUILD=1`, with tests pinning
  identical per-cell output between backends.
- Spherical Voronoi diagrams on the unit sphere via kNN-driven half-space
  clipping: per-cell parallel construction stitched into one consistent graph
  (see `docs/architecture.md`).
- Correctness contract: valid subdivision or a defined error, with strict
  output topology fuzz-asserted at 2-4.5M points in CI, over a soft geometric one;
  see `docs/correctness.md` for the precise statement and the measured
  coincidence margins behind the default weld.
- Delaunay export (`delaunay_triangles()`): the dual triangulation read off
  the stored graph — CCW winding (delaunator/CGAL convention), canonical
  indices, complete (2c−4 triangles), cocircular ties fan-triangulated.
- Point location (`build_locator()` → `SphereLocator`): reusable
  nearest-generator queries in near-constant time per query; welded inputs
  resolve to canonical cells; `locate_many` batches queries across all
  cores.
- API: `compute` / `compute_with` / `compute_with_report`, cell views,
  edge-aligned neighbor adjacency (Delaunay edges), cell areas and
  centroids with a one-call `lloyd_step()`, strict validation, vertex
  compaction, weld introspection, optional serde for the diagram types.
- Stable Rust (MSRV 1.88); explicit SIMD via `wide`.
