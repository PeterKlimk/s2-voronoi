# AGENTS.md

This repo-root file provides guidance for coding agents working in the `voronoi-mesh` crate.

For user-facing crate docs, see `README.md` and `docs/`.

## Toolchain / Constraints

- Stable Rust (MSRV 1.88).
- Run heavy checks in release mode where possible.
- Input points are assumed to be unit-normalized.

## Build & Test

```bash
cargo test --release
cargo clippy --all-targets
cargo fmt
```

Before merging, run everything CI does with `./scripts/check.sh` (`--full` adds the weekly sweeps).

Useful targeted checks:

```bash
# Optimized codegen with internal debug assertions enabled
cargo test --profile checked

# API/correctness suites only
cargo test --release --test api --test correctness
```

## Benchmarking

```bash
# Large-scale benchmark driver
cargo run --release --features tools --bin bench_voronoi -- 100k 500k 1m

# Coarse pipeline timing
VORONOI_MESH_TIMING_KV=1 cargo run --release --features tools,timing --bin bench_voronoi -- 500k --no-preprocess

# Inter-commit perf comparisons
./scripts/bench_build.sh --chain 6
./scripts/bench_run.sh -s 500k -r 20 -m total
```

## Common Environment Knobs

- `RAYON_NUM_THREADS=1`: force single-threaded mode (stable perf comparisons).
- `VORONOI_MESH_TIMING_KV=1`: emit machine-readable coarse phase timing (`timing` feature).
- `VORONOI_MESH_VERIFY=1`: validate every returned diagram.

The authoritative inventory, including diagnostic/oracle knobs and mutation policy, is
`docs/environment-knobs.md`.

## Crate Overview

`voronoi-mesh` computes spherical Voronoi diagrams on the unit sphere (S2) as the dual of a convex
hull built in tiles.

1. Canonicalize inputs and sort them along a Hilbert curve (`tiled/index.rs`).
2. Weld near-coincident generators.
3. Hull each tile with a halo and certify its facets against all generators (`tiled/`).
4. Contract edges that are exactly zero in f32 (`pipeline/output_resolution.rs`).

Tiles agree because predicates are exact and ties are broken by generator index. Never introduce a
tolerance into a topological decision there. The former kNN clipping engine is the git tag
`archive/knn-clipping-engine`.

## Documentation Map

- `README.md`: user-facing overview and API summary.
- `docs/architecture.md`: the algorithm (tiled hull) and module map.
- `docs/correctness.md`: guarantees, outcome classes, and limits.
- `docs/performance.md`: benchmark guidance and perf knobs.
- `docs/environment-knobs.md`: environment-variable ownership and test-mutation policy.
- `docs/work-log.md`: authoritative active triage, dependencies, and backburner.
- `docs/internal/README.md`: index of closed plans, audits, and experiment records.
- `docs/internal/code-quality-closeout.md`: consolidated July 2026 cleanup decisions and evidence.
- `docs/research/README.md`: uncommitted hypotheses and retired design ideas.

## Module Map (Current)

```text
src/
├── lib.rs                         # Public API and feature-gated internal exports
├── types.rs                       # SpherePoint storage + raw input adapters
├── diagram.rs                     # SphericalVoronoi storage
├── cell_layout.rs                 # Internal live cell-span view
├── cell_mesh.rs                   # Explicitly simplified S2 cell meshes + provenance
├── incidence.rs                   # Cells at each vertex, behind the derived views
├── adjacency.rs                   # Generator adjacency derived from diagram/cell mesh
├── delaunay.rs                    # Dual triangulation views
├── validation.rs                  # Topology/consistency checks
├── locate.rs                      # Point-location API
├── measures.rs                    # Area, centroid, and Lloyd geometry
├── spherical_arc.rs               # Owner-conditioned spherical edge geometry
├── embedding.rs                   # World-space sphere projection/adapters
├── error.rs                       # VoronoiError
├── fp.rs                          # Numeric helper ops
├── tolerances.rs                  # Centralized numerical tolerances
├── policy.rs                      # Tuning constants
├── point_audit.rs                 # Profiling-only point audit surface
├── quality.rs                     # Tools-only diagnostic/reference routines
├── pipeline/                      # Stages around construction
│   ├── mod.rs                     # End-to-end orchestration
│   ├── weld.rs                    # Near-coincident merge
│   ├── union_find.rs              # Sets for welding
│   ├── coplanar.rs                # Perturbation of one-circle inputs
│   └── output_resolution.rs       # Exact stored-zero and positive contraction
├── tiled/                         # Construction
│   ├── mod.rs                     # Tiles, certification, output
│   ├── index.rs                   # Sorted sites, bounding-ball tree, close pairs
│   ├── hull.rs                    # Incremental hull of one tile
│   └── geom.rs                    # Predicates and vector helpers
├── serial.rs                      # Rayon stand-ins without `parallel`
├── timing/                        # Coarse whole-pipeline wall timing
└── cube_grid/                     # Grid behind point location
```

`benchmarks/competitors/tiled-hull` is a standalone copy of the engine with moving-site updates.

## Supported Features

- `parallel` (default): rayon-based parallel execution across construction and queries.
- `glam`: public input support and checked `SpherePoint` conversions for `glam::Vec3`.
- `serde`: checked serialization/deserialization support for diagram types.

## Internal Features

These are repository instrumentation, benchmark, comparison, or probe hooks and are not
semver-covered public features:

- `timing`: coarse whole-pipeline wall-clock instrumentation.
- `profiling`: helpers for profiling runs (e.g. inline control).
- `manual_probes`: wholly manual/ignored integration-test targets.
- `tools`: benchmark/utility binaries, the fidelity campaign, and quality diagnostics.

## Tests

Default integration-test targets in `tests/`:

- Core contracts: `api`, `correctness`, `validation`, and `backend_fingerprint`.
- Derived/public views: `delaunay`, `embedding`, and `locate`.
- Geometry and representation regimes: `adversarial`, `concentrated`, `geometric_regressions`, `high_degree`,
  `output_resolution`, `small_n_geometry`, `weird_geometry`, and `weld_cell_survival`.
- Test infrastructure: `env_isolation`; `tests/support/` is shared code, not a test target.

Feature-gated targets declared explicitly in `Cargo.toml`:

- `coincidence_probes` and `robustness_campaign`: `manual_probes`.
- `fidelity_campaign`: `tools`.

## Git Workflow Policy For Agents

- Agents may edit files in workspace as needed for requested tasks.
- Agents may commit without explicit per-turn approval when the requested change is complete, scoped, and validated.
- Do not auto-commit exploratory, partial, or uncertain work; ask before committing in those cases.
- For substantial work, prefer a topic branch like `agent/<short-topic>` unless user says otherwise.
- Keep commits scoped to a single logical change.
- Run relevant validation before commit and report what was run.
- Report the commit hash and message after committing.
- Do not push, force-push, amend, rebase, or reset unless explicitly requested.
- Do not include unrelated file churn just to satisfy formatting/linting unless requested.

## Change Checklist (Recommended)

1. Implement minimal coherent change.
2. Run `cargo fmt`.
3. Run focused tests/checks relevant to changed modules.
4. If broad behavior changed, run `cargo test --release`.
5. Summarize results and residual risks.

## Known Limitations

- Inputs should be unit-normalized.
- Numerical edge cases can still produce degeneracies; use `validation::validate`.
