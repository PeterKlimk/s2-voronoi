# Architecture

voronoi-mesh computes Voronoi diagrams on the unit sphere. It builds the convex hull of the
generators, which is their spherical Delaunay triangulation, in independent tiles, and reads the
Voronoi diagram off the hull's facets. This document describes how that works and where the code
lives.

An earlier engine clipped every cell on its own against nearest neighbours and stitched the cells
together afterwards. It is kept in the git tag `archive/knn-clipping-engine` together with its
documentation; [`internal/clipping-engine-performance.md`](internal/clipping-engine-performance.md)
is its performance record.

## World-space embedding

`SphereEmbedding` keeps translation and uniform scale outside the geometric backend. World-space
sites are converted in f64 to directions from the declared center, normalized with scale-safe
arithmetic, rounded to the backend's canonical f32 unit directions, and then processed by the
unchanged pipeline below. The world-input adapters return the ordinary unit diagram; callers retain
the copyable `SphereEmbedding` to derive world positions and physical areas on demand.

Radial distance from the center is intentionally not part of site identity. Translation and
uniform scaling preserve spherical Voronoi topology, while non-uniform transforms, weighted sites,
and sites whose different radii affect distance do not. Those are different geometric problems,
not embedding modes of this backend.

## Input adaptation

The unit-sphere API has one owned f32 backend buffer. `UnitVec3Like` inputs and the `compute_by`
family both write directly into that allocation before the common validation/canonicalization
pipeline starts. Closure ingest lets application records and foreign or version-mismatched math
types participate without an orphan-rule-sensitive trait implementation or a caller-allocated
coordinate vector. It does not make the diagram generic over the caller's point type, and it does
not provide an f64 path: the closure deliberately returns `[f32; 3]` under the existing storage and
search model.

## Pipeline stages

| Stage | Contract | Owner |
|---|---|---|
| Input adaptation and canonicalization | Convert caller inputs into owned, finite f32 unit directions. | `types.rs`, `lib.rs`, `pipeline/mod.rs` |
| Index and welding | Sort the generators spatially; find pairs closer than the weld radius and merge them. | `tiled/index.rs`, `pipeline/weld.rs` |
| Construction | Build the diagram in tiles; report the cells around very short edges. | `tiled/` |
| Output resolution | Contract edges that are exactly zero in stored f32 without silently deleting a cell. | `pipeline/output_resolution.rs` |
| Original-index remap | Expand to one cell per input and attach the weld map. | `pipeline/mod.rs` |

If all generators lie on one circle, `pipeline/coplanar.rs` moves them slightly off their plane and
the pipeline runs once more.

Validation and derived views are consumers of the returned representation, not hidden repair
stages. `validation.rs` reports subdivision facts; `cell_mesh.rs`, `adjacency.rs`, `delaunay.rs`,
`locate.rs`, and `measures.rs` expose explicit transformations or queries.

## Construction

A facet `(a, b, c)` of the convex hull of points on the sphere has no other point beyond its plane.
The plane cuts the sphere in the circle through `a`, `b` and `c`, so its unit normal is equidistant
from them and at least as far from every other generator: it is the Voronoi vertex of those three
cells. The facets around a generator, in order, are the vertices of its cell.

**Index.** Generators are sorted along a Hilbert curve. Runs of 16 are leaves of an implicit tree of
bounding balls with fan-out 8, whose nodes need no pointers.

**Tiles.** The sorted order is cut into tiles, and workers take tiles as they become free. A tile
builds the hull of its own generators, a few anchors spread over the whole sphere, and a halo of
nearby leaves. Points are inserted incrementally, each starting its search at the previous one.

**Certification.** A tile's facet belongs to the diagram only if no generator anywhere is beyond its
plane. The distance to which every leaf was loaded settles most facets; the tree settles the rest.
A violator is inserted into the tile's hull and the new facets are certified in turn, so the halo
only has to be a good guess. Only facets that touch one of the tile's own generators matter.

**Agreement without repair.** Every predicate is evaluated in f64 with an error bound and falls back
to exact arithmetic. Exact ties, four generators on one circle, are broken by generator index, the
same way in every tile. All tiles therefore compute parts of one triangulation, and a facet on the
border of several tiles is the same triple of generators in each. The tile that owns the first of
the three writes the vertex; the others look it up.

The result does not depend on the number of threads or on scheduling.

**Generators that do not surround the origin.** When they all fit in a hemisphere, some facets face
the origin. Which side of a facet is empty then depends on the side the origin is on; the vertex is
still the outward normal, and cells may have edges close to a semicircle.

Final generators and vertices are stored as `SpherePoint`: a private-field, 12-byte `[f32; 3]`
wrapper enforcing the common finite squared-norm envelope. Backend `glam::Vec3` allocations are
transferred directly into this layout after construction; public packed xyz views borrow the same
memory. Raw inputs remain unchecked until entry canonicalization.

## Module map

- `lib.rs` owns the public compute/configuration/report surface. `types.rs`, `diagram.rs`, and
  `error.rs` own checked point storage, diagram storage/views, and public errors respectively.
- `cell_layout.rs` pairs internal cell records with their shared index buffer and owns live-span
  access, including the stale-tail rule used after edges are contracted in place.
- `cell_mesh.rs` owns explicitly simplified spherical cell meshes and provenance. `incidence.rs`
  lists the cells at each vertex, from which `adjacency.rs`, `delaunay.rs` and `validation.rs` work; `measures.rs` and `spherical_arc.rs` own area, centroid,
  Lloyd, and owner-conditioned edge geometry.
- `embedding.rs` owns f64 world-coordinate projection and delegates unit-sphere geometry to the
  common backend. `locate.rs` owns checked point location. `validation.rs` owns strict
  subdivision checks.
- `tolerances.rs` owns numerical slack and `policy.rs` other tuning constants.
- `pipeline/` owns the stages around construction; `union_find.rs` there supports welding.
- `tiled/` owns construction: `index.rs` the sorted sites, tree and close pairs, `geom.rs` the
  predicates and vector helpers, `hull.rs` the incremental hull of one tile, and `mod.rs` tiles,
  certification and output.
- `cube_grid/` is the cube-map grid behind point location: `build.rs`, `projection.rs`, and the
  certified shell search in `nearest.rs`. It answers point queries faster than the tree except on
  extremely concentrated inputs.
- `serial.rs` stands in for Rayon without the `parallel` feature.
- `timing/` contains coarse whole-pipeline wall timing. `quality.rs` is the `tools`-only quality
  surface.
