# voronoi-mesh

Fast spherical Voronoi diagrams on the unit sphere.

The crate computes the convex hull of the generators, which is their Delaunay triangulation, in
independent tiles, and reads the Voronoi diagram off it. Exact predicates make the tiles agree, so
nothing has to be stitched or repaired afterwards. One million points take roughly 80 ms on 16
cores and half a second on one.

Status: pre-release (0.1). The API is not yet stable. Stable Rust, MSRV 1.88.

## Quickstart

```rust
use voronoi_mesh::compute;

let points = vec![
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
];

let diagram = compute(&points)?;
for cell in diagram.iter_cells() {
    let generator = diagram.generator(cell.generator_index);
    let boundary = cell.vertex_indices.iter().map(|&i| diagram.vertex(i as usize));
    let _ = (generator, boundary);
}

// Packed output is available without allocation or per-point conversion.
let vertex_xyz: &[[f32; 3]] = diagram.vertices_xyz();
# let _ = vertex_xyz;
# Ok::<(), voronoi_mesh::VoronoiError>(())
```

Inputs are assumed unit-normalized. They are canonicalized once at entry (renormalized in f64,
rounded back to f32), so `generators()` may differ from the raw input by ~1 ulp.

Raw f32 input can be supplied as `[f32; 3]`, `(f32, f32, f32)`, `SpherePoint`, or—behind the
`glam` feature—`glam::Vec3`. Diagram generators, vertices, centroids, and Lloyd targets use
`SpherePoint`, whose private packed `[f32; 3]` field
guarantees finite coordinates within `2 * f32::EPSILON` of unit squared length. Use `to_array()`,
`as_array()`, component methods, or the zero-copy `generators_xyz()` / `vertices_xyz()` views to
export into another math, rendering, or serialization format.

For foreign vector types or application records, closure ingest avoids wrapper traits and an
intermediate coordinate vector:

```rust
use voronoi_mesh::compute_by;

struct Site {
    direction: [f32; 3],
    region_id: u64,
}

# let sites = vec![
#     Site { direction: [1.0, 0.0, 0.0], region_id: 0 },
#     Site { direction: [-1.0, 0.0, 0.0], region_id: 1 },
#     Site { direction: [0.0, 1.0, 0.0], region_id: 2 },
#     Site { direction: [0.0, -1.0, 0.0], region_id: 3 },
#     Site { direction: [0.0, 0.0, 1.0], region_id: 4 },
#     Site { direction: [0.0, 0.0, -1.0], region_id: 5 },
# ];
let diagram = compute_by(&sites, |site| site.direction)?;
# let _ = (diagram, sites[0].region_id);
# Ok::<(), voronoi_mesh::VoronoiError>(())
```

`compute_with_by` and `compute_with_report_by` provide the configured and report-bearing forms.
The extractor runs once per item directly into the backend-owned input allocation.

### Spheres in world coordinates

Keep the geometric computation in stable unit-sphere coordinates while embedding the result at
any finite center and positive radius whose axis-aligned extent remains representable in f64:

```rust
use voronoi_mesh::{compute_on_sphere, SphereEmbedding};

let sphere = SphereEmbedding::new([10.0, -5.0, 2.0], 3.0)?;
let points = [
    [13.0, -5.0, 2.0],
    [7.0, -5.0, 2.0],
    [10.0, -2.0, 2.0],
    [10.0, -8.0, 2.0],
    [10.0, -5.0, 5.0],
    [10.0, -5.0, -1.0],
];
let diagram = compute_on_sphere(&points, sphere)?;
let world_vertex = sphere.point_to_world(diagram.vertex(0));
# let _ = world_vertex;
# Ok::<(), Box<dyn std::error::Error>>(())
```

World inputs use f64 and are interpreted by their direction from the center: their radial distance
is deliberately discarded. The adapter returns the ordinary canonical unit diagram; callers retain
the lightweight `SphereEmbedding` and map stored points with `point_to_world`, areas with
`solid_angle_to_area`, and queries with `project_world_to_point` or `project_world_points`. This keeps one geometry API and
no duplicate topology or geometry buffers. With the default `parallel` feature and a multi-threaded
Rayon pool, large world inputs are snapshotted once
in bounded chunks and projected across the pool before the unchanged unit-sphere backend begins.
Smaller inputs and single-threaded pools stay serial.

## What you get

- `SphericalVoronoi`: checked `SpherePoint` generator/vertex storage, shared vertex list, and
  per-cell boundary indices. Packed xyz slice views are zero-copy.
- `cell_area(i)`, `cell_centroid(i)` — spherical areas and centroids.
- `lloyd_step()` — one centroidal-relaxation iteration.
- `build_adjacency()` — per-cell Voronoi neighbors aligned with boundary edges (the Delaunay
  edges of the generator set).
- `delaunay_triangles()` — the dual triangulation as `Vec<[u32; 3]>`.
- `build_locator()` — reusable point-location; `locate(q)` maps any finite, nonzero direction to
  its cell in near-constant time, while `locate_many(&[q])` batches across cores and reports the
  lowest invalid query index. `locate_point` and `locate_many_points` skip repeated validation and
  normalization for queries already stored as checked `SpherePoint` values.
- `SphereEmbedding` / `compute_on_sphere` — scale-safe world-input projection returning the same
  canonical unit diagram; the embedding maps stored results and queries explicitly.
- `validation::validate` — strict subdivision check.
- `weld_map()` — generators merged as coincident (see Correctness).
- `ComputeOutput::into_elided_cell_mesh()` — explicit cold conversion that may remove
  unrepresentable zero-geometry cells and returns a separately typed, validated spherical cell
  mesh with original-input provenance.
- `compute_simplified[_with]` — construction-aware positive stored-chord simplification. The
  threshold is supplied before construction and safe terminal edges are processed in one
  deterministic, cell-preserving batch.

Configuration is through `compute_with(points, VoronoiConfig)`; `compute_with_report` additionally
returns what was welded, perturbed, or contracted. The `_by` variants provide the same behavior for
closure-based ingest. Defaults handle coincident and degenerate inputs;
`CellKillingPolicy::Error` is available when a consumer requires exact stored-zero resolution to
fail rather than preserve an unrepresentable generator cell. Consumers that instead accept removal
can call `into_elided_cell_mesh` on the successful report-bearing Preserve result. The cell mesh
does not expose locator, Delaunay, or Lloyd methods because simplification can break those Voronoi
interpretations. Positive simplification is opt-in before computation: its threshold is a
unit-sphere chord length in `(0, 2]`, each retired source vertex stays within that chord distance
of its retained representative, and successful output is a validated abstract spherical cell
complex rather than a Voronoi diagram of the retained sites. See
[docs/correctness.md](docs/correctness.md).

## How it works

On the sphere, a facet of the convex hull of the generators is a Delaunay triangle, and its outward
normal is a Voronoi vertex. The generators are sorted along a space-filling curve and cut into tiles.
Each tile hulls its own generators plus a halo of nearby ones, then certifies every facet it needs
against all generators, inserting any that were missed. Predicates are exact and ties are broken by
generator index, so neighbouring tiles find identical facets and share vertices by key.
[docs/architecture.md](docs/architecture.md) has the full description.

An earlier version clipped each cell separately, following Ray et al., *Meshless Voronoi on the GPU*
(2018), and stitched the cells into one graph. That engine is kept in the git tag
`archive/knn-clipping-engine`.

## Correctness

Every shared edge agrees in multiplicity and orientation and the spherical Euler characteristic
holds, by construction. Full strict validation is available through `validation::validate`, is
included in `compute_with_report`, and can gate plain `compute` with `VORONOI_MESH_VERIFY=1`.

The topology is that of the canonicalized f32 generators projected onto the sphere; vertices are
rounded to f32 when stored. Near-coincident generators are welded and inputs on one circle are
perturbed, by default, and both are reported. [docs/correctness.md](docs/correctness.md) states the
guarantees and limits precisely.

## Performance

[docs/performance.md](docs/performance.md) has reference numbers and covers benchmarking.

Applications that repeatedly build similarly sized diagrams can explicitly retain construction
scratch between calls:

```rust
use voronoi_mesh::VoronoiWorkspace;

let mut workspace = VoronoiWorkspace::new();
let first = workspace.compute(&points)?;
let second = workspace.compute(&points)?;
workspace.clear(); // release retained scratch when the batch is finished
# let _ = (first, second);
# Ok::<(), voronoi_mesh::VoronoiError>(())
```

The workspace does not change results or require platform-specific allocator settings. It retains
memory proportional to the point count plus a buffer per worker, so ordinary `compute` remains the
better one-shot API.

## Supported Cargo features

- `parallel` (default): Rayon parallelism across eligible build and query work.
- `glam`: `UnitVec3Like` input support for `glam::Vec3` and checked `SpherePoint` conversions.
- `serde`: `Serialize`/checked `Deserialize` for diagram types; invalid stored sphere points are
  rejected rather than silently normalized.

Other Cargo features (`timing`, `manual_probes`, and `tools`) are internal repository instrumentation, comparison, benchmark,
or probe hooks. They are not semver-covered API. See [performance.md](docs/performance.md) for the
supported benchmark workflows.

## License

MIT OR Apache-2.0
