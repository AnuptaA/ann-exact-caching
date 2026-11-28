#!/usr/bin/env python3
"""DiskANN's own cost of an insert and a delete (11-28, for the update-overhead figure, next to the cache's cost per update): a fresh
in-memory dynamic index (FreshVamana, diskannpy DynamicMemoryIndex, one thread) built by inserting the first N0 database vectors, then
M more inserts and M deletes timed one at a time. Graph degree and build list as the workload's DiskANN index (SPACEV R 64 / L 100,
TriviaQA R 96 / L 100, LAION / MedRAG R 64 / L 100). A disk index takes updates through such an in-memory index (FreshDiskANN), then
merges; the merge is not timed here (a lower bound on DiskANN's cost per update).
-> results/update_cost/diskann_<w>.json

  OMP_NUM_THREADS=1 taskset -c 92 .venv-ann/bin/python simulations/approximate_hits/diskann_insert_cost.py spacev-aker-0.6 [--n0 200000 --m 5000]
"""
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
RES = Path("simulations/approximate_hits/results")
GRAPH = {"spacev": (64, 100), "triviaqa": (96, 100), "rc-diffusiondb": (64, 100), "medrag": (64, 100)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload")
    ap.add_argument("--n0", type=int, default=200000)
    ap.add_argument("--m", type=int, default=5000)
    a = ap.parse_args()
    import diskannpy as dk
    from simulations.approximate_hits.prep_io import load_prep
    db, _, _, _ = load_prep(RES / "online" / a.workload)
    fam = next(k for k in GRAPH if a.workload.startswith(k))
    R, L = GRAPH[fam]
    rng = np.random.default_rng(0)
    ids = rng.choice(len(db), a.n0 + a.m, replace=False)
    X = np.ascontiguousarray(np.asarray(db[np.sort(ids)], np.float32))
    idx = dk.DynamicMemoryIndex(distance_metric="l2", vector_dtype=np.float32, dimensions=X.shape[1], max_vectors=a.n0 + a.m + 10,
                                complexity=L, graph_degree=R, num_threads=1)
    t0 = time.perf_counter()
    for i in range(a.n0):
        idx.insert(X[i], np.uint32(i + 1))
    build = time.perf_counter() - t0
    ins = []
    for i in range(a.n0, a.n0 + a.m):
        s = time.perf_counter()
        idx.insert(X[i], np.uint32(i + 1))
        ins.append(time.perf_counter() - s)
    dels = []
    for i in rng.choice(a.n0, a.m, replace=False):
        s = time.perf_counter()
        idx.mark_deleted(np.uint32(i + 1))
        dels.append(time.perf_counter() - s)
    s = time.perf_counter()
    idx.consolidate_delete()
    cons = time.perf_counter() - s
    out = dict(workload=a.workload, dim=int(X.shape[1]), n0=a.n0, m=a.m, graph_degree=R, build_list=L, threads=1,
               build_s=build, insert_ms_mean=1e3 * float(np.mean(ins)), insert_ms_p50=1e3 * float(np.median(ins)),
               delete_mark_ms_mean=1e3 * float(np.mean(dels)), consolidate_s=cons, consolidate_ms_per_delete=1e3 * cons / a.m)
    (RES / "update_cost").mkdir(parents=True, exist_ok=True)
    (RES / "update_cost" / f"diskann_{a.workload}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
