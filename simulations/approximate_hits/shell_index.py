"""IVF index over the live shell samples (--shell-scope indexed), PQ shells only.

The samples' reconstructed vectors are clustered into about sqrt(n) cells with k-means. The core prunes a cell when
d(q, centroid) - radius > nr and counts the samples within nr in the others with the same codes as the whole-sample scan,
so the count is identical to --shell-scope all. The core invalidates the index whenever the live sample set changes.
"""
import time

import numpy as np
from scipy import sparse

KMEANS_ITERS = 6
SEED = 0


def reconstruct(codes: np.ndarray, pivots: np.ndarray, centroid: np.ndarray, chunk: list) -> np.ndarray:
    """PQ reconstruction of the given code rows: centroid + the chosen pivot rows, chunk by chunk."""
    out = np.empty((len(codes), pivots.shape[1]), np.float32)
    for m in range(len(chunk) - 1):
        a, b = chunk[m], chunk[m + 1]
        out[:, a:b] = pivots[codes[:, m], a:b] + centroid[a:b]
    return out


def n_cells(n: int) -> int:
    return max(1, int(np.ceil(np.sqrt(n))))


def kmeans(x: np.ndarray, c: int, iters: int = KMEANS_ITERS, seed: int = SEED, block: int = 20000):
    """Lloyd iterations on float32 data; returns centroids and the assignment of every row."""
    rng = np.random.default_rng(seed)
    cent = x[rng.choice(len(x), c, replace=False)].copy()
    assign = np.zeros(len(x), np.int64)
    for _ in range(iters + 1):
        cn = (cent ** 2).sum(axis=1)
        for i in range(0, len(x), block):
            d = cn[None, :] - 2.0 * (x[i:i + block] @ cent.T)
            assign[i:i + block] = d.argmin(axis=1)
        counts = np.bincount(assign, minlength=c)
        onehot = sparse.csr_matrix((np.ones(len(x), np.float32), (assign, np.arange(len(x)))), shape=(c, len(x)))
        sums = onehot @ x
        nonempty = counts > 0
        cent[nonempty] = sums[nonempty] / counts[nonempty, None]
    return cent, assign


def build(core, codes, pivots, centroid, chunk) -> dict:
    """Clusters the core's live non-cached samples and installs the index. Returns timing and size."""
    t0 = time.perf_counter()
    slots, ids = core.live_samples()
    n = len(slots)
    if n == 0:
        core.clear_shell_index()
        return {"n": 0, "cells": 0, "seconds": time.perf_counter() - t0}
    x = reconstruct(codes[ids], pivots, centroid, chunk)
    c = min(n_cells(n), n)
    cent, assign = kmeans(x, c)
    dist = np.sqrt(((x - cent[assign]) ** 2).sum(axis=1))
    rad = np.zeros(c, np.float32)
    np.maximum.at(rad, assign, dist.astype(np.float32))
    order = np.argsort(assign, kind="stable")
    start = np.zeros(c + 1, np.int32)
    np.cumsum(np.bincount(assign, minlength=c), out=start[1:])
    core.set_shell_index(np.ascontiguousarray(cent), rad, start, np.ascontiguousarray(slots[order], dtype=np.int32))
    return {"n": int(n), "cells": int(c), "seconds": time.perf_counter() - t0}
