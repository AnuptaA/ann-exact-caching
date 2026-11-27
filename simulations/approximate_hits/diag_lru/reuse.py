#!/usr/bin/env python3
"""Reuse structure of a request stream, for the LRU-vs-ours diagnosis (11-26): for every request i, the earlier requests j < i
that could serve it from an LRU entry (j's top-K, K = 20 = LRU's entry size): |top10(i) & top20(j)| >= thr (9 = retention
0.9 from that one entry). Writes, per request: the number of such earlier requests ("coverers"), the position of the most
recent and second most recent one, and whether i exactly repeats an earlier request (same query id).

  python3 simulations/approximate_hits/diag_lru/reuse.py WORKLOAD [--thr 9]   -> results/lru_dive/<w>/reuse_thr<thr>.npz
"""
import os
import sys
import time
import argparse
from collections import defaultdict
import numpy as np

RES = "simulations/approximate_hits/results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload")
    ap.add_argument("--thr", type=int, default=9)
    ap.add_argument("--K", type=int, default=20)
    a = ap.parse_args()
    P = f"{RES}/online/{a.workload}"
    s = np.load(f"{P}/streams.npz")["trace"].astype(np.int64)
    topf = f"{P}/top128.npy" if os.path.exists(f"{P}/top128.npy") else f"{P}/top500.npy"
    top = np.load(topf, mmap_mode="r")
    T = np.asarray(top[s, :a.K])
    N = len(s)
    post = defaultdict(list)
    nprev = np.zeros(N, np.int32)
    last = np.full(N, -1, np.int64)
    last2 = np.full(N, -1, np.int64)
    exact_prev = np.zeros(N, bool)
    seen = set()
    t0 = time.time()
    for i in range(N):
        lists = [post[v] for v in T[i, :10] if v in post]
        if lists:
            u, c = np.unique(np.concatenate([np.asarray(x, np.int64) for x in lists]), return_counts=True)
            cov = u[c >= a.thr]
            nprev[i] = len(cov)
            if len(cov):
                last[i] = cov[-1]
            if len(cov) > 1:
                last2[i] = cov[-2]
        exact_prev[i] = s[i] in seen
        seen.add(s[i])
        for v in T[i]:
            post[v].append(i)
        if i % 20000 == 0:
            print(i, f"{time.time() - t0:.0f}s", flush=True)
    out = f"{RES}/lru_dive/{a.workload}"
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(f"{out}/reuse_thr{a.thr}.npz", nprev=nprev, last=last, last2=last2, exact_prev=exact_prev)
    W = 20000
    m = np.arange(N) >= W
    print(f"{a.workload}: post-warm-up requests {m.sum()}; earlier coverers 0: {np.mean(nprev[m] == 0):.3f}, "
          f"exactly 1: {np.mean(nprev[m] == 1):.3f}, >=2: {np.mean(nprev[m] >= 2):.3f}; exact repeats {np.mean(exact_prev[m]):.3f}")


if __name__ == "__main__":
    main()
