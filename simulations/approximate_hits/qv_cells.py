#!/usr/bin/env python3
"""cell.json files for qv_real.py: one per (workload, cache size), under results/qvcache_real/<workload>/b<size>/cell.json.
  python3 simulations/approximate_hits/qv_cells.py medrag-ip:0.001 rc-diffusiondb:0.01 ..."""
import sys
import json
from pathlib import Path
import numpy as np

sys.path.insert(0, ".")
from simulations.approximate_hits.run_e2e_oracle_trace import WORKLOADS, AKER      # noqa: E402

RES = Path("simulations/approximate_hits/results")


def ensure_base(w, db_path):
    """The PCA sample file (uint32 n, uint32 dim, float32 data; 50K random database vectors), once per workload, hard-linked into
    every cell directory (qv_real.py fits QVCache's PCA on a 1/1000 sample of it)."""
    import os
    f = RES / "qvcache_real" / w / "base.bin"
    if not f.exists():
        db = np.load(db_path, mmap_mode="r")
        idx = np.sort(np.random.default_rng(0).choice(len(db), 50000, replace=False))
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f.with_suffix(".tmp"), "wb") as fh:
            np.array([len(idx), db.shape[1]], dtype=np.uint32).tofile(fh)
            for i in range(0, len(idx), 5000):
                np.asarray(db[idx[i:i + 5000]], np.float32).tofile(fh)
        os.replace(f.with_suffix(".tmp"), f)
    return f


def make(w, b, k=10):
    prep = RES / "online" / w
    meta = json.loads((prep / "meta.json").read_text())
    p = AKER / WORKLOADS[meta["trace"]]["base"]
    db = p.with_name(p.stem + "-f32.npy")
    top = prep / "top500.npy" if (prep / "top500.npy").exists() else prep / "top128.npy"
    out = RES / "qvcache_real" / w / f"b{b:g}"
    out.mkdir(parents=True, exist_ok=True)
    base = ensure_base(w, db)
    if not (out / "base.bin").exists():
        import os
        os.link(base, out / "base.bin")
    stream = np.load(prep / "streams.npz")["trace"]
    np.save(out / "stream.npy", stream)
    n_db = int(np.load(db, mmap_mode="r").shape[0])
    cell = dict(workload=w, budget_frac=b, db=f"/ann/{db}", q=f"/ann/{prep}/q.npy", top=f"/ann/{top}", stream=f"/ann/{out}/stream.npy",
                warmup=min(20000, len(stream) // 5), budget=int(round(b * n_db)), k=k, n_db=n_db)
    (out / "cell.json").write_text(json.dumps(cell, indent=1))
    print(w, b, cell["budget"], "vectors,", len(stream), "requests, warm-up", cell["warmup"])


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        w, b = arg.split(":")
        make(w, float(b))
