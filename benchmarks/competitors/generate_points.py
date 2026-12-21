#!/usr/bin/env python3
"""Generate shared packed-f32 sphere inputs outside timed benchmark regions."""

import argparse
from pathlib import Path

import numpy as np


def parse_count(text: str) -> int:
    suffix = text[-1:].lower()
    scale = {"k": 1_000, "m": 1_000_000}.get(suffix, 1)
    number = text[:-1] if scale != 1 else text
    return int(float(number) * scale)


def fibonacci(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64)
    y = 1.0 - (2.0 * i + 1.0) / n
    radius = np.sqrt(1.0 - y * y)
    theta = np.float64(2.0 * np.pi) * i / np.float64(1.618033988749895)
    return np.column_stack((radius * np.cos(theta), y, radius * np.sin(theta)))


def uniform(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1.0, 1.0, n)
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    radius = np.sqrt(1.0 - z * z)
    return np.column_stack((radius * np.cos(theta), z, radius * np.sin(theta)))

def cap_points(centers: np.ndarray, radii: np.ndarray, rng) -> np.ndarray:
    r = radii * np.sqrt(rng.uniform(0.0, 1.0, len(centers)))
    theta = rng.uniform(0.0, 2.0 * np.pi, len(centers))
    helper = np.where(np.abs(centers[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t1 = np.cross(centers, helper)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(centers, t1)
    points = centers + t1 * (r * np.cos(theta))[:, None] + t2 * (r * np.sin(theta))[:, None]
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def mega(n: int, seed: int) -> np.ndarray:
    """80% of sites in one 0.05 rad cap, as in bench_voronoi."""
    bulk = int(n * 0.8)
    rng = np.random.default_rng(seed + 1)
    center = np.tile([[0.0, 0.0, 1.0]], (bulk, 1))
    return np.vstack((uniform(n - bulk, seed), cap_points(center, np.full(bulk, 0.05), rng)))


def clustered(n: int, seed: int) -> np.ndarray:
    """90% in n/1000 caps of log-uniform radius, as in bench_voronoi."""
    rng = np.random.default_rng(seed + 1)
    count = max(n // 1000, 1)
    centers = uniform(count, seed + 2)
    radii = 0.005 * 20.0 ** rng.uniform(0.0, 1.0, count)
    pick = rng.integers(0, count, n)
    points = cap_points(centers[pick], radii[pick], rng)
    background = rng.uniform(0.0, 1.0, n) < 0.1
    points[background] = uniform(n, seed + 3)[background]
    return points


def stereographic_grid(n: int, seed: int, jitter: bool) -> np.ndarray:
    """Map a planar raster back to S2 with the north pole as projection pole."""
    count = n - 1
    side = int(np.ceil(np.sqrt(count)))
    spacing = 2.0 / max(side - 1, 1)
    indices = np.arange(count, dtype=np.int64)
    u = -1.0 + spacing * (indices % side)
    v = -1.0 + spacing * (indices // side)
    if jitter:
        rng = np.random.default_rng(seed)
        amplitude = spacing * 1e-3
        u += rng.uniform(-amplitude, amplitude, count)
        v += rng.uniform(-amplitude, amplitude, count)

    radius_squared = u * u + v * v
    denominator = radius_squared + 1.0
    points = np.empty((n, 3), dtype=np.float64)
    points[0] = (0.0, 0.0, 1.0)
    points[1:, 0] = -2.0 * v / denominator
    points[1:, 1] = 2.0 * u / denominator
    points[1:, 2] = (radius_squared - 1.0) / denominator
    return points

def planar_grid(n: int) -> np.ndarray:
    """Create an exact integer raster for Fade2D predicate measurements."""
    side = int(np.ceil(np.sqrt(n)))
    indices = np.arange(n, dtype=np.int64)
    points = np.ones((n, 3), dtype=np.float64)
    points[:, 0] = indices % side
    points[:, 1] = indices // side
    return points


def repair_duplicate_f32_points(points: np.ndarray, seed: int) -> tuple[np.ndarray, int]:
    """Deterministically resample sites that collide after f32 conversion."""
    points = np.ascontiguousarray(points, dtype="<f4")
    repaired = 0
    rng = np.random.default_rng(seed ^ 0x5_3256_4F52_4F4E_4F49)

    while True:
        packed = points.view(np.dtype((np.void, 12))).ravel()
        _, first = np.unique(packed, return_index=True)
        duplicate = np.ones(len(points), dtype=bool)
        duplicate[first] = False
        indices = np.flatnonzero(duplicate)
        if len(indices) == 0:
            return points, repaired

        z = rng.uniform(-1.0, 1.0, len(indices))
        theta = rng.uniform(0.0, 2.0 * np.pi, len(indices))
        radius = np.sqrt(1.0 - z * z)
        points[indices] = np.column_stack(
            (radius * np.cos(theta), z, radius * np.sin(theta))
        ).astype("<f4")
        repaired += len(indices)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("count", type=parse_count)
    parser.add_argument(
        "--dist",
        choices=(
            "fib",
            "uniform",
            "mega",
            "clustered",
            "stereo-grid",
            "stereo-grid-jitter",
            "planar-grid",
        ),
        default="fib",
    )
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    if args.dist == "fib":
        points = fibonacci(args.count)
    elif args.dist == "uniform":
        points = uniform(args.count, args.seed)
    elif args.dist == "mega":
        points = mega(args.count, args.seed)
    elif args.dist == "clustered":
        points = clustered(args.count, args.seed)
    elif args.dist == "planar-grid":
        points = planar_grid(args.count)
    else:
        points = stereographic_grid(
            args.count, args.seed, args.dist == "stereo-grid-jitter"
        )
    points, repaired = repair_duplicate_f32_points(points, args.seed)
    if not np.all(np.isfinite(points)):
        raise RuntimeError("generated points are not finite")
    if args.dist != "planar-grid":
        lengths = np.linalg.norm(points.astype(np.float64), axis=1)
        if np.max(np.abs(lengths - 1.0)) > 1e-6:
            raise RuntimeError("generated points are not unit vectors")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    points.tofile(args.output)
    print(
        f"wrote {args.count} {args.dist} points to {args.output} "
        f"({points.nbytes} bytes, repaired_duplicates={repaired})"
    )


if __name__ == "__main__":
    main()
