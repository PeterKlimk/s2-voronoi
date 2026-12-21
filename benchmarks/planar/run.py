#!/usr/bin/env python3
"""Pinned, rotated comparison of planar Delaunay codes, one process per run."""
import argparse
import os
import re
import statistics
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("inputs", nargs="+")
ap.add_argument("--bins", type=Path, required=True, help="build.sh output")
ap.add_argument("--rust", type=Path, required=True, help="cargo target/release")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--backends", nargs="+", required=True)
a = ap.parse_args()

threads = str(a.threads)
env = os.environ | {"RAYON_NUM_THREADS": threads, "PARLAY_NUM_THREADS": threads}


def command(backend, data):
    if backend == "tiled":
        return [a.rust / "bench-tiled-delaunay", data, "2"]
    if backend in ("delaunator", "spade"):
        return [a.rust / "rust-contenders", data, backend]
    return [a.bins / backend, data, threads, "2"]


for data in a.inputs:
    runs = {b: [] for b in a.backends}
    topology = {}
    for i in range(a.rounds):
        k = i % len(a.backends)
        for b in a.backends[k:] + a.backends[:k]:
            pin = ["taskset", "-c", f"0-{a.threads - 1}"]
            out = subprocess.run(
                pin + command(b, data), env=env, capture_output=True, text=True, check=True
            ).stdout
            ms = [float(x) for x in re.findall(r"^RESULT.*construct_ms=(\S+)", out, re.M)]
            runs[b].append((ms[0], ms[-1]))
            topology[b] = re.search(r"topology=(\S+)", out)[1]
    print(f"{Path(data).stem}, {threads} thread(s): median ms cold / second run in process")
    for b, r in sorted(runs.items(), key=lambda x: statistics.median(c for c, _ in x[1])):
        cold, warm = zip(*r)
        same = "" if topology[b] == topology[a.backends[0]] else "  different topology"
        print(
            f"  {b:11s}{statistics.median(cold):8.0f} /{statistics.median(warm):6.0f}"
            f"   cold range {min(cold):.0f}-{max(cold):.0f}{same}"
        )
