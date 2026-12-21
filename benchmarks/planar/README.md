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
| uniform | 1 | **273** | 359 | 530 | 525 | 533 | 615 | 716 | 1,841 |
| sunflower | 1 | **232** | 329 | 242 | - | - | - | - | - |
| clustered | 1 | **281** | 361 | 423 | 573 | 533 | 602 | 712 | - |
| uniform 4M | 1 | **1,059** | - | 2,462 | - | - | - | - | - |
| sunflower 4M | 1 | **1,051** | - | 1,239 | - | - | - | - | - |
| uniform | 16 | **46** | 159 | | | | | | 258 |
| sunflower | 16 | **39** | 143 | | | | | | 224 |
| clustered | 16 | **55** | 204 | | | | | | 233 |
| uniform 4M | 16 | **193** | - | | | | | | 946 |

Blank entries are serial codes; `-` was not run. The first three code columns
are the latest campaign: 9 rounds at 1M on one thread, 11 on 16, 3 and 7 at 4M.
The others are from an earlier, quieter one. Other programs were using the
machine during the latest, which mostly shows in the 16-thread rows.

Small inputs on one thread, 15 rounds. delaunator is best at 10k throughout and
at 100k on sunflower; its sort benefits from that input arriving in radial order.

| Input | tiled | Fade2D | delaunator |
|---|---:|---:|---:|
| uniform 10k | 3.3 | 3.3 | **2.5** |
| sunflower 10k | 3.2 | 3.2 | **1.9** |
| clustered 10k | 3.3 | 3.2 | **2.5** |
| uniform 100k | **29.5** | 35.2 | 38.2 |
| sunflower 100k | 28.0 | 32.8 | **20.5** |
| clustered 100k | 36.6 | **34.8** | **34.8** |

- All codes but PBBS return the same triangles on uniform and clustered inputs.
  PBBS uses inexact predicates and ten artificial outer points in place of the
  convex hull, so it omits some boundary triangles.
- Timed regions differ slightly: tiled also emits adjacency, Triangle is asked
  for triangles only, and the others keep their own structures.
- Not covered: GPU codes, commercial codes other than Fade2D, `f32` input, and
  codes that were merely not found.
- Weakness: when a very large share of all sites is exactly cocircular, every
  certificate must examine all of them and the time becomes quadratic.

## What tuning showed

One-thread uniform 1M, best repeat in process, from 365 ms:

- Loading only the foreign sites inside each margin, instead of whole 16-site
  leaves, together with 20,000-site tiles: 316 ms. Extra insertions fell from
  39% to 16%.
- Inserting every 64th site, then every 8th, then the rest: 291 ms. Triangles
  created per insertion fell from 7.4 to 6.2; about 6 is the floor.
- Smaller margins lose. A triangle outside the margin needs a tree search,
  which costs more than the insertion it saves.
- Tiles of 40,000 sites save another 5% on one thread but balance worse on 16.
  Choosing by thread count would make output order depend on the machine.

A second pass aimed at one thread, from 320 to 232 ms on sunflower 1M:

- Results are written to their final place as soon as all earlier tiles are
  counted, and the buffers reused. A triangle shared between tiles belongs to
  the earliest, so nothing waits on a later tile. Workers must take tiles in
  order; Rayon's own splitting made 16 threads 10% slower.
- Triangles are built in place. Returning them by value had them assembled on
  the stack and copied with wide loads that stall on the narrow stores. Whether
  that happened depended on inlining and moved total time by 20%.
- Halo queries run once per 8 leaves, Hilbert keys use a table, certificates
  avoid the root and division, and histograms scale with the input.
- Rejected: transparent huge pages (from 25% faster to 90% slower, by input and
  code) and LTO (no gain once triangles are built in place).
