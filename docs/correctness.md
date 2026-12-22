# Correctness

What the crate guarantees about its output, what it doesn't, and how it handles inputs at the edge
of what f32 can represent.

## The guarantee

For finite, unit-normalized input within representation capacity, `compute` either returns a
defined error or a **consistent spherical mesh**:

- every edge is shared by exactly two cells, with opposite orientation
- Euler characteristic `V - E + F = 2`
- representation invariants required by the safe accessors hold

This follows from the construction rather than from a check afterwards. Every facet is certified
against all generators with predicates that are exact and break ties by generator index, so all
tiles compute parts of the same triangulation (see [`architecture.md`](architecture.md)).

`validation::validate` checks the result independently, including connectivity, duplicate faces and
vertices, and antipodal edges. `compute_with_report` runs it unconditionally;
`VORONOI_MESH_VERIFY=1` enables it as a return gate for plain `compute`. Campaigns and tests use
that gate; ordinary production does not pay for it.

**Which sites.** The diagram is that of the directions of the canonicalized f32 generators, that is,
of the generators projected exactly onto the unit sphere. A stored f32 vector is about 1e-7 off
unit length, and measuring from it instead gives a slightly different diagram: a difference that
only shows where generators are about that close. The projection is evaluated in f64, so where four
generators are within f64 rounding of one circle, the choice between the two triangulations follows
the rounded positions.

**Positions.** Vertices are computed in f64 and stored as f32. The topology is decided before that
rounding, so a cell or edge smaller than the f32 spacing can be right as a graph and still have
coinciding or slightly disordered stored corners.

Stored spherical directions use the checked `SpherePoint` representation. Each value has finite
components and an f64-evaluated squared norm within `2 * f32::EPSILON` of one, produced by
normalizing in f64 and rounding once to f32. This is a storage envelope, not a claim of exact unit
length. Private fields prevent safe arbitrary-bit construction, and checked serde rejects altered
off-sphere values rather than renormalizing them. The packed `#[repr(transparent)]` `[f32; 3]`
layout and zero-copy xyz views do not imply that a Rust slice is itself a stable C ABI container or
that every GPU uniform/storage layout accepts a 12-byte stride.

The predicates assume IEEE-754 binary64 round-to-nearest arithmetic without flushing relevant
subnormal values, and a correctly rounded `f64::sqrt`.

Features near the resolution floor (epsilon-length edges, vertices from near-cocircular generators)
require an explicit output policy. After construction, the
baseline deterministically contracts maximal components of distinct vertex IDs with exactly equal
stored f32 coordinates when the local
quotient leaves every effective cell representable and structurally valid. It preserves and
reports a component that would reduce a cell below three vertices or fail the quotient checks.
Thus the default preserves one cell per effective generator, but can still return reported
zero-geometry features when fixed output precision cannot embed that topology injectively. A
caller that requires cell-killing zero geometry to fail can select `CellKillingPolicy::Error`;
after every safe contraction, a remaining cell-killing transaction returns
`VoronoiError::CellEliminationRequired` with affected original input indices. If preprocessing
welded an affected effective cell, every original member of that weld class is named. A caller
that instead accepts generator removal can consume a successful `ComputeOutput` through
`into_elided_cell_mesh`, receiving a separately typed valid spherical cell mesh with explicit
`input -> Option<cell>` provenance. It does not inherit Voronoi locator, Delaunay, or Lloyd claims.

`compute_simplified` and `compute_simplified_with` are the opt-in approximation surfaces for
positive edges. Their unit-sphere chord threshold is known before construction. Construction
reports the cells around edges shorter than it; after exact-zero resolution, stored-f32 coordinates
promoted to f64 confirm the candidates inclusively. Candidates are considered
once in deterministic length/key order and form components only while a triangle-inequality radius
bound keeps every retired source vertex within epsilon of its retained representative. One
cell-preserving affected-cell batch is locally certified and then strictly validated. Positive
edges exposed by that batch are reported rather than recursively simplified. The returned
`SphericalCellMesh` is valid, but its retained boundaries are not promised to remain Voronoi
bisectors.

Construction reports every cell around both ends of an edge that may be that short, using the f64
vertex positions with an allowance for rounding. Only those cells are examined, so inputs without
short edges pay almost nothing.

Full validation counts canonical cells with fewer than three exact stored positions. Under
`Preserve` this remains representation telemetry, not a topology defect: a combinatorially coherent
cell can occupy fewer than three output directions, including an alternating two-position cycle
with no adjacent zero edge. This check is deliberately part of full validation rather than the
ordinary construction path; report-bearing computation already runs it, while callers of plain
`compute` can request it explicitly with `validation::validate`.

`OutputResolutionReport` records detected, contracted, declined, and remaining exact-zero features;
validation's independent `zero_length_edges` count remains a representation note rather than a
topology failure.

## Coincident generators (welding)

Generators closer than a fixed radius (~1.4e-6 chord) are **welded** into one cell before
construction; the radius is derived from f32 rounding with a measured safety margin (~8x over the
worst adversarial construction). The margin was measured on the former clipping engine. Welded
inputs share a canonical cell, exposed through
`weld_map()`.

Construction itself needs far less separation: without welding, exact duplicates are a
`DegenerateInput` error, and so can be generators within about 1e-8 of each other, over which the
sphere is flat in f64. Close generators are welded because their cells can round to nothing in f32.
Uniform random f32 data contains sub-radius pairs by birthday statistics around the low millions of
points, so welded output is normal at scale, not exceptional. Callers who certify their own
separation can disable welding (`PreprocessMode::Disabled`); `MergeWithin(r)` sets an explicit
radius.

Welding and the cell-killing output policy are related. If the surviving generators have minimum
geodesic separation `alpha`, each exact cell contains the cap of radius `alpha / 2` around its
generator, so a weld radius that dominates the rounding error of the stored vertices prevents a
whole cell from collapsing. The default radius (about 1.35e-6) has a large margin over f32 rounding
(about 6e-8 per component), but no composed bound has been written down, so validation still reports
collapsed cells. Welding does not rule out zero-length edges between nearly cocircular generators.

Precisely, welding forms a graph whose edges satisfy
`computed_f32_distance_squared < computed_f32_radius_squared`. Exact computed equality is not an
edge. Weld classes are the graph's transitive connected components, represented by their lowest
original input index. This is an explicit quotient policy, not a promise that every class member
lies within one radius of its representative: a chain of individually sub-radius pairs can have
endpoints much farther apart. The report and `weld_map()` expose the resulting quotient.

## Degenerate input

Affinely coplanar spherical input is rank-deficient: all generators lie on one great or small
circle, and its exact endpoint-pair diagram is either lower-dimensional or contains ambiguous
exact-pi lune edges. By default (`DegenerateMode::PerturbCoplanar`) the pipeline runs normally and,
only on failure, certifies exact affine coplanarity over the canonical f32 generators and retries
once with a deterministic off-plane perturbation. A conservative compatibility classifier also
retains support for nominal full great circles whose f32 canonicalization prevents an exact
certificate. The returned diagram is a nearby full-dimensional one and the report records that
perturbation. `DegenerateMode::Strict` returns a clean error instead.

## Near-semicircle derived geometry

Legitimate Voronoi edges may approach pi when the generators lie in a common hemisphere. Endpoint
cross products and normalized chord interpolation are ill-conditioned there. Strict validation,
area, centroid, Lloyd targets, and optional quality sampling recover the supporting bisector plane
from the edge's two owning generators. Exact-pi endpoint pairs remain unrepresentable without an
arc identity and therefore take the explicit coplanar perturbation policy described above.

The diagram does not retain neighbor ids solely for these rare measures. Ordinary calls stay
degree-local; observing a near-pi edge triggers a cold sparse scan for only the requested owner
pairs, and `lloyd_step` batches all affected cells into one such scan.

## Outcomes

A call resolves to one of:

- **Success** — a consistent diagram. With welding, the returned diagram keeps one
  cell per input while twins alias their canonical boundary. Dense solved-space cells remain
  available allocation-free through `SphericalVoronoi::iter_effective_cells`.
- **Defined error** — `UnsupportedGeometry` (all generators on one circle, in strict mode), `RepresentationLimit` (storage/index capacity), `DegenerateInput`
  (repeated generators without welding, or too many pairs to weld), `CellEliminationRequired` (the selected
  output policy cannot remove zero geometry without deleting named generator cells), or
  `ComputationFailed` (an internal inconsistency). These fail cleanly, without panic.
- **Panic** — reserved for internal invariant violations that indicate a bug, not an input class.

## Not promised

- Exact vertex positions. Use exact arithmetic and a different performance class if you need them.
- Anything about input outside the envelope beyond a clean error: non-finite values are rejected;
  sub-weld coincidence is welded; rank-deficient input is perturbed (or errors in strict mode).
- Stable vertex ordering or index assignment across versions.

Unit-length input is assumed, not enforced (it is canonicalized once at entry, so output
generators may differ from the raw input by ~1 ulp). Non-finite components are rejected with an
index-bearing `InvalidInput`.

Locator queries have a deliberately broader radial-direction contract than generator input. Every
finite, nonzero f32 vector is normalized in f64 and rounded once to f32 before both candidate
ranking and shell certification. Scaling a query by a positive finite factor therefore cannot
change its cell. A zero or non-finite single query returns `SphereQueryError`; a batch returns
`IndexedSphereQueryError` naming the lowest invalid query index before location begins. The batch
normalization buffer is intentional correctness state, not part of the stored diagram. Callers
that already hold checked `SpherePoint` queries can use `locate_point` or `locate_many_points`;
those infallible paths preserve the same ranking model without revalidating or renormalizing.

## Spheres in world coordinates

`compute_on_sphere` extends the coordinate contract, not the geometric model. A validated
`SphereEmbedding` supplies a finite f64 center and positive radius. Each finite world input other
than the center is interpreted only by its ray from that center and normalized in f64 before the
ordinary f32 unit-sphere computation. Consequently:

- off-shell inputs are radially projected rather than rejected;
- `embedding.point_to_world(diagram.generator(i))` reconstructs the backend's canonicalized shell
  generator, not the original world input;
- topology and reports describe the recovered f32 directions, so embeddings that lose direction
  information during world-coordinate rounding cannot promise bit-identical results;
- core areas remain steradians; `solid_angle_to_area` multiplies them by `radius²` and may be
  positive infinity if the mathematical physical area exceeds finite f64 range;
- `MergeWithin` and the default weld radius retain dimensionless unit-chord semantics;
- the world centroid is the on-shell spherical/Lloyd target, not an unconstrained Euclidean center
  of mass.

World-input conversion failures use the original slice index in `InvalidInput`. Once conversion
succeeds, backend errors and report diagnostics retain the same original-versus-effective index
domains documented by `compute_with_report`; embedding does not remap those diagnostics.

The embedding constructor ensures shell coordinates are finite, but a very small radius can still
round away when added to a much larger center. Using f64 transformations cannot recover detail
already lost in source coordinates. Ellipsoids, sphere fitting, weighted sites, and unequal radial
site distances are outside this API's contract.
