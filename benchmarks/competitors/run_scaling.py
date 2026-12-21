#!/usr/bin/env python3
"""Thread-scaling duel between this crate and tiled-hull, for many-core hosts.

Each measurement is one process pinned to the first logical CPU of T distinct
cores; thread counts above the core count add SMT siblings. Backend order
alternates by round. The crate is also run with VORONOI_MESH_BIN_COUNT=2T when
that exceeds its 96-bin default, so a fixed layout cannot handicap it.
"""

import argparse
import collections
import os
from pathlib import Path
import re
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "target/competitors"


def core_order() -> list[int]:
    """Allowed CPUs, one per core first, filling each package in turn."""
    seen: collections.Counter = collections.Counter()
    keyed = []
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        package = int((topology / "physical_package_id").read_text())
        siblings = (topology / "thread_siblings_list").read_text().strip()
        keyed.append((seen[siblings], package, cpu))
        seen[siblings] += 1
    return [cpu for _, _, cpu in sorted(keyed)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", default=["4m", "10m"])
    parser.add_argument("--dists", nargs="+", default=["fib", "uniform"])
    parser.add_argument("--threads", nargs="+", type=int)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--interleave", action="store_true",
                        help="wrap runs in numactl --interleave=all")
    args = parser.parse_args()

    cpus = core_order()
    threads = args.threads or [t for t in (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
                               if t < len(cpus)] + [len(cpus)]
    crate = OUT / "rust/release/bench_compare"
    tiled = OUT / "tiled-hull/release/bench-tiled-hull"
    print("backend,dist,size,threads,round,construct_ms")
    results = collections.defaultdict(list)
    for dist in args.dists:
        for size in args.sizes:
            data = OUT / "data" / f"{dist}-{size}-seed12345.f32"
            if not data.exists():
                subprocess.run(["python3", ROOT / "benchmarks/competitors/generate_points.py",
                                data, size, "--dist", dist], check=True,
                               stdout=subprocess.DEVNULL)
            for round_ in range(args.rounds):
                for t in threads:
                    if t > len(cpus):
                        parser.error(f"{t} threads requested, {len(cpus)} CPUs available")
                    runs = [("crate", crate, {}), ("tiled", tiled, {})]
                    if 2 * t > 96:
                        runs.append(("crate-2T-bins", crate, {"VORONOI_MESH_BIN_COUNT": str(2 * t)}))
                    if round_ % 2:
                        runs.reverse()
                    for name, binary, extra in runs:
                        command = ["taskset", "-c", ",".join(map(str, cpus[:t])), binary, data]
                        if args.interleave:
                            command = ["numactl", "--interleave=all"] + command
                        text = subprocess.run(
                            command, check=True, text=True, capture_output=True,
                            env={**os.environ, "RAYON_NUM_THREADS": str(t), **extra}).stdout
                        ms = float(re.search(r"construct_ms=([0-9.]+)", text)[1])
                        results[dist, size, t, name].append(ms)
                        print(f"{name},{dist},{size},{t},{round_},{ms:.1f}", flush=True)
            print(f"# {dist} {size}: median ms (speedup over {threads[0]} threads)")
            for t in threads:
                row = [f"# T={t:3d}"]
                medians = {}
                for name in ("crate", "crate-2T-bins", "tiled"):
                    if values := results.get((dist, size, t, name)):
                        medians[name] = statistics.median(values)
                        base = results[dist, size, threads[0], name.split("-")[0]]
                        row.append(f"{name} {medians[name]:.0f} "
                                   f"({statistics.median(base) / medians[name]:.2f}x)")
                best = min(v for k, v in medians.items() if k != "tiled")
                row.append(f"crate/tiled {best / medians['tiled']:.2f}")
                print("  ".join(row), flush=True)


if __name__ == "__main__":
    main()
