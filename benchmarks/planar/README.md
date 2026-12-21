# Planar Delaunay comparison

`tiled-delaunay/` is the planar port of `../competitors/tiled-hull`: independent
Hilbert tiles, every triangle certified against all sites, exact predicates with
id-based tie-breaking. It returns triangles and half-edge adjacency for distinct
`f64` points that are not all collinear; anything else is an error. `--verify`
runs an independent exact audit of the output.

`contenders.cpp` wraps Triangle, CGAL, Fade2D, Geogram and PBBS; the
`rust-contenders` binary wraps delaunator and spade. `build.sh` lists the
checkouts it needs, and Triangle comes from Geogram's bundled copy.

```bash
python3 generate.py uniform-1m.f64 uniform 1000000
./build.sh OUT
RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path tiled-delaunay/Cargo.toml
python3 run.py uniform-1m.f64 --bins OUT --rust tiled-delaunay/target/release \
  --threads 16 --rounds 9 --backends tiled fade2d pbbs
```

## December 2026 result

Ryzen 9 5900XT (16 cores), native builds, pinned, rotated order. Median
milliseconds of the first call in a fresh process; 1M sites unless noted.
CGAL 6.2.1 (Boost multiprecision, no GMP), Fade2D 2.17.3 (its student licence
stops at 1M), Geogram 1.10.3, PBBS `3932578`, delaunator 1, spade 2.

| Input | Threads | tiled | Fade2D | delaunator | spade | CGAL | Triangle | Geogram | PBBS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 1 | 411 | **334** | 464 | 525 | 533 | 615 | 716 | 1,841 |
| clustered | 1 | 450 | **357** | 421 | 573 | 533 | 602 | 712 | - |
| uniform | 16 | **46** | 132 | | | | | | 258 |
| sunflower | 16 | **44** | 129 | | | | | | 224 |
| clustered | 16 | **50** | 176 | | | | | | 233 |
| uniform 4M | 16 | **166** | - | | | | | | 946 |

Blank entries are serial codes. One-thread medians are over 3 rounds (PBBS: 1),
16-thread over 9 (4M: 5).

- tiled against Fade2D on uniform 1M at 1, 2, 4, 8 and 16 threads: 411/334,
  213/321, 112/207, 64/147 and 46/132 ms.
- All codes but PBBS return the same triangles on uniform and clustered inputs.
  PBBS uses inexact predicates and ten artificial outer points in place of the
  convex hull, so it omits some boundary triangles.
- Timed regions differ slightly: tiled also emits adjacency, Triangle is asked
  for triangles only, and the others keep their own structures.
- Not covered: GPU codes, commercial codes other than Fade2D, `f32` input, and
  codes that were merely not found.
- Weakness: when a very large share of all sites is exactly cocircular, every
  certificate must examine all of them and the time becomes quadratic.
