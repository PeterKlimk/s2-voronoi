#!/usr/bin/env bash
# Build the C++ contenders. Contraction stays off: FMA would silently break the
# error-free transformations behind exact predicates.
# Needs CGAL_ROOT, FADE_ROOT, FADE_LIB, GEOGRAM_ROOT, GEOGRAM_LIB, PBBS_ROOT.
set -euo pipefail
cd "$(dirname "$0")"
out=${1:?usage: build.sh OUTPUT_DIR}
mkdir -p "$out"
opt="-O3 -march=native -ffp-contract=off -DNDEBUG -w"
cxx="g++ -std=c++20 $opt contenders.cpp"
tri=$GEOGRAM_ROOT/src/lib/geogram/third_party/triangle
pbbs=$PBBS_ROOT/benchmarks/delaunayTriangulation/incrementalDelaunay
pids=()
(gcc $opt -I"$GEOGRAM_ROOT/src/lib" -DTRILIBRARY -DANSI_DECLARATORS -DNO_TIMER -DREAL=double -DVOID=int \
  -c "$tri/triangle.c" -o "$out/triangle.o"
 $cxx -DUSE_TRIANGLE -I"$tri" "$out/triangle.o" -o "$out/triangle") & pids+=($!)
$cxx -DUSE_CGAL -DCGAL_DISABLE_GMP -DCGAL_DISABLE_MPFR -I"$CGAL_ROOT/include" \
  -o "$out/cgal" & pids+=($!)
$cxx -DUSE_FADE2D -I"$FADE_ROOT/include_fade2d" "$FADE_LIB" \
  -Wl,-rpath,"$(dirname "$FADE_LIB")" -o "$out/fade2d" & pids+=($!)
$cxx -DUSE_GEOGRAM -I"$GEOGRAM_ROOT/src/lib" "$GEOGRAM_LIB" \
  -Wl,-rpath,"$(dirname "$GEOGRAM_LIB")" -o "$out/geogram" & pids+=($!)
$cxx -DUSE_PBBS -mcx16 -pthread -I"$pbbs" "$pbbs/delaunay.C" -o "$out/pbbs" & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done
