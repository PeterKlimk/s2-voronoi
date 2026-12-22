# Performance

## Reference numbers

Milliseconds for plain `compute`, best of eight (old engine: best of four), on a 16-core Ryzen that
was busy with other work, so read them as rough. "Old" is the clipping engine in the git tag
`archive/knn-clipping-engine`.

| 1M points | threads | old | current |
|---|---:|---:|---:|
| uniform | 16 | 160 | 85 |
| Fibonacci | 16 | 106 | 74 |
| clustered | 16 | 303 | 121 |
| mega | 16 | 2,384 | 138 |
| uniform | 1 | 826 | 553 |
| Fibonacci | 1 | 1,008 | 407 |

Counters are steadier than times on such a machine. One 1M build on one thread takes, in user and
kernel mode together:

| 1M points | old | current |
|---|---:|---:|
| uniform | 7.2 G cycles | 4.1 G cycles |
| Fibonacci | 5.2 G cycles | 3.2 G cycles |

Peak resident memory of a process that builds the 1M uniform diagram, input included, is 149 MB on
one thread and 256 MB on 16 (old: 276 and 418 MB).

### Welding pass, December 2026

The tables above predate two changes, which leave the output bit for bit the same. Close pairs are
now found through the cells of the sorting curve, with a tree search only for sites next to a cell
border. Removing welded sites, which nearly every random input beyond about 2M points needs, is now
parallel. Best times of alternating runs, again on a busy machine:

| input | threads | before | after |
|---|---:|---:|---:|
| uniform 1M | 1 | 458 ms | 364 ms |
| Fibonacci 1M | 1 | 449 ms | 346 ms |
| Fibonacci 1M | 16 | 81 ms | 58 ms |
| mega 1M | 16 | 135 ms | 96 ms |
| uniform 4M | 16 | 520 ms | 282 ms |

Retired instructions fell 28-29% on uniform and Fibonacci at 1M and 12% on mega. Uniform 1M on 16
threads was too noisy to separate (74 and 75 ms), though its cycles fell 16%.

### Read-out pass, December 2026

Again with identical output. Reading a finished tile now touches one cache line per facet instead of
three arrays, the facet error bound is simpler, and searches of the site tree by nearby sites share
their first steps. Change over the welding pass, in user mode, medians of 7-8 alternating pairs:

| 1M points | instructions | cycles, 1 thread | cycles, 16 threads |
|---|---:|---:|---:|
| uniform | -12% | -18% | -14% |
| Fibonacci | -13% | -20% | -17% |
| mega | -17% | -19% | -16% |

### Prefetching, December 2026

The assembly of the hot loops showed the read-out waiting for facets: a tile has 2.5 MB of them, in an
order the processor cannot guess but the code knows. Fetching them ahead takes 30-40% off the
read-out, and fetching input points ahead takes 15-40% off gathering them in curve order. Those
figures compare samples in these loops with samples in unchanged code of the same run. Whole builds
of 1M points take about 2% fewer cycles on one thread, and on 16 threads 9% (uniform) and 5%
(Fibonacci), though that machine was busy and the last two are rough.

Fetching the cell table ahead of its scattered writes, and keeping the lists of an insertion in
registers instead of `Vec`s, made no measurable difference.

An `f64::max` that ignores NaN saves another 3% of instructions but no cycles.

Tried without gain: tiles of 20-45 thousand sites (up to 6% fewer instructions, slower on 16
threads), smaller halo margins (more tree searches than they save), other insertion strides (within
1%), and huge pages through `GLIBC_TUNABLES` (slower on 16 threads, inconsistent on one). An
insertion creates 6.2 facets on average, close to the 6 expected of a random order.

Tried without gain: divide and conquer (Guibas-Stolfi merges along the Hilbert cuts, same exact
predicates and ties) instead of insertion within a tile. The prototype gave the same triangulations
but took 17% more instructions and 18-24% more cycles on uniform and Fibonacci, and 50% and 44% more
on mega. Per site it computes about 7 planes and 20 side tests, where insertion computes 8 planes
and does about as many tests. The merging alone was roughly 12% cheaper than inserting. Reading out
cost about twice as much, partly because insertion leaves every facet's plane behind; with an equally
good read-out it would at best break even.

The cost is dominated by inserting points into the tiles' hulls. A tile's halo is work that a
single hull would not do, and is what independence between threads costs.

`VoronoiWorkspace` keeps the index and per-worker buffers between calls. What it saves is mostly
page faults, so it matters most for repeated builds on many threads.

## Derived views

Billions of user cycles for one call on a million uniform generators, one thread, before and after
the December 2026 rewrite on shared per-vertex cell lists (`incidence.rs`):

| Call | Before | After |
| --- | ---: | ---: |
| `validate` | 10.1 | 0.9 |
| `build_adjacency` | 1.8 | 0.7 |
| `delaunay_triangles` | 1.9 | 0.6 |
| `lloyd_step` | 1.5 | 1.3 |

All four now also run in parallel. A diagram with a defect is validated a second time by the slower
code that counts every kind.

[`internal/clipping-engine-performance.md`](internal/clipping-engine-performance.md) is the
performance record of the former engine. Its measurement advice still applies; its numbers, knobs
and open queue do not.

## Point-location queries

Point location reduces each complete shell layer to its nearest key without sorting
the other candidates. September 2026 native counter comparisons at 100k generators
and one million canonical queries removed about 42% of whole-process instructions;
the query loop took roughly half the time on uniform and Fibonacci inputs. Sparse
inputs benefit less. Exact tie ordering and shell certificates are preserved; see
the [experiment record](internal/september-2026-optimization.md) and
`cargo run --release --example bench_locator -- 100000 250000 4 uniform`.

`SphereLocator::locate` accepts arbitrary finite, nonzero f32 directions and therefore validates
and normalizes each raw query in f64. `locate_many` first materializes a canonical 12-byte direction
per query so the subsequent grid search can run in parallel and invalid batches can report the
lowest input index deterministically. At one million queries, that buffer is about 12 MB and lives
alongside the returned index vector.

When queries are reused or already canonical, construct `SpherePoint` values once and call
`locate_point` or `locate_many_points`. These infallible paths skip the normalization and canonical
input buffer; the batched form allocates only its returned indices. In the 2026-07 point-API review,
raw-query normalization cost about 93 retired instructions/query and 2.4% native single-threaded
locator time. The serial prepass made the raw multithreaded batch about 5.1% slower; the checked
point path exists for throughput-sensitive repeated queries.

## Building for speed

Run benchmarks in release. `RUSTFLAGS="-C target-cpu=native"` is hardly worth it: AVX2 saves 0-3% of
cycles on a Zen 3 processor, and choosing it at run time saved nothing measurable.

## Running the benchmarks

The benchmark binaries need the `tools` feature:

```bash
cargo run --release --features tools --bin bench_voronoi -- 100k 500k 1m
```

Useful flags:

- `--dist {fib|uniform|clustered|bimodal|gradient|outlier|splittable|mega|cubed|great-circle}`
  and `--dist-param` —
  non-uniform distributions need tiles of very different extent.
  Benchmark across a few of these, not uniform alone. `cubed` is a deterministic projected quad
  grid with O(n) degree-4 vertices, which exercises exact predicates and ties.
  `great-circle` is a narrow perturbed band whose cells are long and thin;
  its coordinate jitter defaults to 0.01 and is controlled by `--dist-param`.
- `fib` evaluates the unbounded phase and latitude in f64 before storing f32 coordinates.
- `--validate` — compare against the convex-hull ground truth (slow; capped at 100k).
- `--no-preprocess` — skip welding (isolates construction cost).
- `--reuse-workspace` — retain construction scratch across `--repeat` iterations. The first
  iteration is cold; compare aggregate repeated runs and account for the retained memory.

## Knobs

- `RAYON_NUM_THREADS=1`: single-threaded, for stable comparisons.
- `VORONOI_MESH_TIMING_KV=1` with `--features timing`: machine-readable wall time per stage. It
  only times whole stages; use a sampling profile for anything finer:

```bash
cargo build --profile profiled --features tools --bin bench_voronoi
perf record -e cycles:u -F 999 -- target/profiled/bench_voronoi 3m --dist uniform -n 5
perf report --no-children
```

The complete inventory is in [`environment-knobs.md`](environment-knobs.md).

## Comparing commits

The machine is noisy — per-binary code-layout shifts alone are ~1-2% at 500k single-threaded — so
compare commits with interleaved paired runs, not back-to-back batches, and treat sub-1% deltas as
noise. When comparing manually copied binaries, invoke them through equal-length alias paths as the
scripts do: different `argv[0]` lengths alone measurably changed uniform-path retired work on the
reference host, despite byte-identical executable `.text`:

```bash
./scripts/bench_build.sh --chain 6
./scripts/bench_run.sh -s "500k 2m" -d "uniform mega" --seeds "1 2 3" --csv out.csv
```

`bench_run.sh` sweeps sizes x distributions x seeds, runs the commits interleaved, and emits a
CSV. Prefer hardware counters (`perf stat`) over wall time for behavior decisions; wall time on
this class of machine drifts more than most single optimizations are worth.

For a first-pass hardware-counter comparison of the same built artifacts:

```bash
./scripts/bench_build.sh --chain 2
./scripts/bench_perf.sh -s 500k -d fib -r 9 --csv /tmp/bench_perf.csv
```

The counter runner rotates version order, defaults to one Rayon thread pinned to CPU 0, and emits
raw tidy CSV rather than prematurely aggregating results. Compare instructions first, then cycles,
branches/misses, and cache behavior. Use the included context-switch and CPU-migration counts to
identify contaminated samples. If counters do not resolve the decision, use `bench_run.sh
--converge` for longer paired wall-time runs.

### Counter calibration on the noisy reference box

A 2026-07 control run compared two 500k single-thread binaries with behaviorally identical release
code over nine paired rounds. Retired instructions and branches were stable to a few parts per
million. The paired cycles ratio had an approximately ±1.2% 95% interval; hardware cache counters
were noisier. Hardware branch misses showed a false-looking ~0.8% separation, while Cachegrind's
deterministic branch simulator differed by only 18 of ~704k predicted misses on a 10k run.

Accordingly, use retired instructions/branches as the primary structural signal, paired cycles as
the primary hardware-cost signal, and Cachegrind (`--branch-sim=yes`) or `llvm-mca`/`cargo asm` for
attribution. Treat hardware branch/cache misses as corroborating evidence rather than a standalone
verdict on this machine. Effects below the cycles noise floor should proceed to longer paired
`bench_run.sh --converge` runs.

## Positive simplification

Construction-aware positive simplification has a separate probe:

```bash
RAYON_NUM_THREADS=1 cargo run --release --features tools --bin bench_simplify -- \
  10000 1e-4 10
```

Arguments are point count, unit-sphere chord threshold, and timed rounds. The probe measures the
complete construction-aware computation. Its output distinguishes confirmed candidates, accepted and declined contractions, newly exposed edges, removed vertices,
and the maximum representative-displacement bound.
