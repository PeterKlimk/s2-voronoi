#!/usr/bin/env python3
"""Write planar test sites as packed little-endian f64 xy pairs (needs NumPy)."""
import sys

import numpy as np

path, kind, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rng = np.random.default_rng(12345)
if kind == "uniform":
    p = rng.random((n, 2))
elif kind == "sunflower":  # the planar analogue of a Fibonacci sphere
    i = np.arange(n) + 0.5
    t = i * np.pi * (3 - np.sqrt(5))
    p = np.sqrt(i / n)[:, None] * np.stack([np.cos(t), np.sin(t)], axis=1)
elif kind == "clustered":  # 100 Gaussian blobs, widths spanning 100x
    centre = rng.random((100, 2))
    width = 10 ** rng.uniform(-4, -2, 100)
    k = rng.integers(0, 100, n)
    p = centre[k] + rng.normal(size=(n, 2)) * width[k][:, None]
else:
    sys.exit("kind: uniform | sunflower | clustered")
p.astype("<f8").tofile(path)
