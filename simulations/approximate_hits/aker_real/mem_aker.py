#!/usr/bin/env python3
"""Memory of the real Aker (or Proximity+) after its warm-up and at the end of the replayed stream, against the same process with an
empty cache (round m01-memory). The database and the answer file are memory-mapped and stay out of the anonymous-memory figure
(mem_probe.py); the library's own total (its status text) is recorded as a cross-check.

  AKER_SHIM=libakershim_init.so AKER_INIT_FRAC=0.02 LD_LIBRARY_PATH=... python3 mem_aker.py --prep P --pool-frac F --backend-file B --out O
  LD_LIBRARY_PATH=<aker_prox lib>... python3 mem_aker.py ... --prox-frac 0.05 --out O      (Proximity+)
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

import eval_aker_real as ear  # noqa: E402
from simulations.approximate_hits import mem_probe  # noqa: E402


def library_mb(status):
    found = re.search(r"Total: ([0-9.]+) MB", status)
    return float(found.group(1)) if found else None


def snap(out, label, ak, stats, step):
    status = ak.status()
    return mem_probe.snapshot(out, label, requests=step, library_mb=library_mb(status), status=status, stats=dict(stats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--pool-frac", type=float, required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--risk", type=float, default=0.35)
    ap.add_argument("--alpha-tighten", type=float, default=0.25)
    ap.add_argument("--alpha-loosen", type=float, default=1.1)
    ap.add_argument("--prox-frac", type=float, default=None)
    ap.add_argument("--backend-file", default=None)
    ap.add_argument("--backend-target", default="0.95")
    ap.add_argument("--max-requests", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        out.unlink()
    prep = Path(a.prep)
    db, q, top, stream = ear.load(prep, "trace")
    n_req = len(stream) if a.max_requests is None else min(a.max_requests, len(stream))
    warmup = min(20000, n_req // 5)
    if a.prox_frac is not None:
        rows = np.random.default_rng(0).choice(len(q), min(5000, len(q)), replace=False)
        nn = np.asarray(db[np.asarray(top[rows, 0], dtype=np.int64)], dtype=np.float32)
        os.environ["AKER_GLOBAL_THRESH"] = repr(a.prox_frac * float(np.median(((q[rows] - nn) ** 2).sum(axis=1))))
    world = ear.World(SimpleNamespace(data_change="none", schedule="gradual", backend_recall=1.0, backend_seed=123, k=a.k, delta=0,
                                      backend_file=a.backend_file, backend_target=a.backend_target), prep, top)
    pool = int(a.pool_frac * len(db))
    mem_probe.snapshot(out, "before_create", pool_slots=pool, n_db=int(len(db)), dim=int(q.shape[1]))
    ak = ear.Aker(q.shape[1], pool, a.k, 0, a.risk, a.alpha_tighten, a.alpha_loosen)
    stats = {"hit": 0, "miss": 0, "inserts": 0}
    snap(out, "after_create", ak, stats, 0)
    t0 = time.time()
    for i in range(n_req):
        qi = int(stream[i])
        kind, _, _, _ = ak.lookup(qi + 1, q[qi])
        if kind in (1, 2, 4):
            stats["hit"] += 1
        else:
            stats["miss"] += 1
            nid = world.answer(qi, a.k)
            ok, _ = ak.insert(qi + 1, q[qi], nid + 1, np.ascontiguousarray(db[nid], dtype=np.float32))
            stats["inserts"] += int(bool(ok))
        if i + 1 == warmup:
            snap(out, "warmup_end", ak, stats, i + 1)
    snap(out, "end", ak, stats, n_req)
    ak.close()
    print(json.dumps({"seconds": time.time() - t0, "stats": stats, "pool_slots": pool}), flush=True)


if __name__ == "__main__":
    main()
