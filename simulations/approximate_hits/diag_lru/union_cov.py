#!/usr/bin/env python3
"""Union coverage of a request stream (LRU-vs-ours diagnosis, 11-26): for every request i, how many of its true top-10
are in the union of the top-20 lists of ALL earlier requests (what an LRU cache of K = 20 entries holds if it never
evicts and admitted every earlier request; hits are not admitted, so this is an upper bound on its contents), and in
the union of the earlier requests' top-20 that themselves had at least one earlier coverer (|top10 & top20| >= 9 of an
earlier request, i.e. a request a "second-occurrence" admission rule would have admitted).

  python3 simulations/approximate_hits/diag_lru/union_cov.py WORKLOAD   -> results/lru_dive/<w>/union_cov.npz
"""
import os
import argparse
import numpy as np

RES = "simulations/approximate_hits/results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload")
    a = ap.parse_args()
    P = f"{RES}/online/{a.workload}"
    s = np.load(f"{P}/streams.npz")["trace"].astype(np.int64)
    topf = f"{P}/top128.npy" if os.path.exists(f"{P}/top128.npy") else f"{P}/top500.npy"
    top = np.load(topf, mmap_mode="r")
    T = np.asarray(top[s, :20])
    reuse = np.load(f"{RES}/lru_dive/{a.workload}/reuse_thr9.npz")
    nprev = reuse["nprev"]
    nv = int(top.shape[0] and T.max()) + 1
    in_all = np.zeros(nv, bool)
    in_rep = np.zeros(nv, bool)
    N = len(s)
    cov_all = np.zeros(N, np.int8)
    cov_rep = np.zeros(N, np.int8)
    for i in range(N):
        t10 = T[i, :10]
        cov_all[i] = in_all[t10].sum()
        cov_rep[i] = in_rep[t10].sum()
        in_all[T[i]] = True
        if nprev[i] >= 1:
            in_rep[T[i]] = True
    np.savez_compressed(f"{RES}/lru_dive/{a.workload}/union_cov.npz", cov_all=cov_all, cov_rep=cov_rep)
    m = np.arange(N) >= 20000
    print(f"{a.workload}: post-warm-up share with >= 9 of top-10 in the union of ALL earlier top-20s: {np.mean(cov_all[m] >= 9):.3f}; "
          f"in the union of earlier top-20s of requests that had an earlier coverer: {np.mean(cov_rep[m] >= 9):.3f}; "
          f"distinct vectors in the all-union at the end: {int(in_all.sum())}")


if __name__ == "__main__":
    main()
