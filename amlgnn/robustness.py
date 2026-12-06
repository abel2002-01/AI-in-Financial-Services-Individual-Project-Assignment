"""Robustness perturbations applied to the TEST period only.

* feature noise   - Gaussian noise with sigma = level * (training std) on all features
* edge dropping   - remove a random share of the test-period edges (missing data)
* camouflage      - every illicit test transaction gets k new edges to random
                    licit/unknown transactions of the same time step: a simple
                    adversary that hides inside a legitimate-looking neighbourhood

The 72 dataset-provided aggregated features cannot be recomputed after a
perturbation (the raw data is anonymised), so they stay as they were; our own
graph features "G" and the GNN's message passing do see the change.
"""
from __future__ import annotations

import time

import numpy as np

from .data import EllipticData


def feature_noise(data: EllipticData, rows: np.ndarray, level: float, std: np.ndarray, rng) -> np.ndarray:
    x = data.x.copy()
    if level > 0:
        noise = rng.standard_normal((rows.sum(), x.shape[1])).astype(np.float32) * (level * std)
        x[rows] += noise
    return x


def drop_edges(data: EllipticData, rows: np.ndarray, frac: float, rng) -> np.ndarray:
    src, dst = data.edge_index
    in_period = rows[src]
    drop = in_period & (rng.random(src.size) < frac)
    return data.edge_index[:, ~drop]


def camouflage(data: EllipticData, rows: np.ndarray, k: int, rng) -> np.ndarray:
    """Add k edges illicit -> random non-illicit node of the same time step."""
    if k == 0:
        return data.edge_index
    new_src, new_dst = [], []
    illicit = np.flatnonzero(rows & (data.y == 1))
    for t in np.unique(data.time[illicit]):
        pool = np.flatnonzero(rows & (data.time == t) & (data.y != 1))
        srcs = illicit[data.time[illicit] == t]
        new_src.append(np.repeat(srcs, k))
        new_dst.append(rng.choice(pool, size=srcs.size * k, replace=True))
    extra = np.vstack([np.concatenate(new_src), np.concatenate(new_dst)])
    return np.hstack([data.edge_index, extra])


def time_it(fn, repeats: int = 20) -> float:
    """Median wall time of fn() in milliseconds."""
    fn()  # warm-up
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))
