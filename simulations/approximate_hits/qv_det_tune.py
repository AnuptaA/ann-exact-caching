#!/usr/bin/env python3
"""Tuning of the official QVCache with the deterministic build (third_party/qvcache-det, qv_real.py --det) on a fixed grid, one job
list over all cells (results/qvcache_det/<workload>/b<size>/runs). Stage 1 on a prefix of the stream, stage 2 (qv_det_final.py) on the full stream.

  QV_DIR=... QV_RES=qvcache_det QV_PCA_SAMPLE_RATE=10 QV_CPUSET=60-95 python3 simulations/approximate_hits/qv_det_tune.py CELL ... [--workers 20]
"""
import os
import sys
import json
import shutil
import argparse
import itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).parent))
import qv_bytes                                                    # noqa: E402
import qv_charge                                                   # noqa: E402
import qv_sweep                                                    # noqa: E402
from qv_sweep import RES, REPO, _run, tag                          # noqa: E402

OLD = REPO / "simulations/approximate_hits/results/qvcache_real"


def grid():
    """Settings (D, mini, p, pca_dim, buckets, max_regions); max_regions 0 is no cap."""
    if os.environ.get("QV_GRID_JSON"):          # [[D, mini, p, pca_dim, buckets, max_regions], ...] (scripts/rounds/baseline_settings.py)
        return [tuple(x) + (0,) * (6 - len(x)) for x in json.loads(os.environ["QV_GRID_JSON"])]
    g = []
    for (dims, bk), D, m in itertools.product([(16, 8), (32, 16)], [0.0, 0.05, 0.15, 0.3], [2, 4]):
        g.append((D, m, 0.5, dims, bk, 0))
    for D in (0.0, 0.15):
        for p in (0.1, 0.9):
            g.append((D, 2, p, 16, 8, 0))
    return g


def cap_feasible(w, b, dims, cap):
    """A capped setting is charged `cap` regions: skip it when that leaves no room for 4 points. No cap: decided after the run."""
    if not cap:
        return True
    cell = json.loads((RES / w / f"b{b}" / "cell.json").read_text())
    if not cell.get("dim"):
        return True
    return qv_bytes.feasible(cell["budget_bytes"], cell["dim"], cell["native_coord_bytes"], dims, cap)


def write_base(db, path, n):
    """.bin file (uint32 n, uint32 dim, float32 data) of n random database vectors (as qv_real.write_base)"""
    import numpy as np
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(db), min(n, len(db)), replace=False))
    with open(path, "wb") as f:
        np.array([len(idx), db.shape[1]], dtype=np.uint32).tofile(f)
        for i in range(0, len(idx), 20000):
            np.asarray(db[idx[i:i + 20000]], np.float32).tofile(f)


def prep_cell(w, b):
    """cell.json copied from the first-version folder; the PCA sample file (100K database vectors) once per workload, hard-linked in."""
    d = RES / w / f"b{b}"
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "cell.json").exists():
        shutil.copy(OLD / w / f"b{b}" / "cell.json", d / "cell.json")
    base = RES / w / "base_pca100k.bin"
    if not base.exists():
        sys.path.insert(0, str(Path(__file__).parent))
        import numpy as np
        cell = json.loads((d / "cell.json").read_text())
        db = np.load(cell["db"].replace("/ann", str(REPO)), mmap_mode="r")
        db = db[:int(cell.get("n_db") or len(db))]
        write_base(db, base, 100000)
    if not (d / "base_pca100k.bin").exists():
        __import__("os").link(base, d / "base_pca100k.bin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--max-queries", type=int, default=40000)
    a = ap.parse_args()
    jobs = []
    for c in a.cells:
        w, b = c.split(":")
        prep_cell(w, b)
        skipped = []
        for D, m, p, dims, bk, cap in grid():
            if not cap_feasible(w, b, dims, cap):
                skipped.append(dict(D=D, mini=m, p=p, pca_dim=dims, buckets=bk, max_regions=cap))
                continue
            try:
                charge = qv_charge.charge_args(w, b, dims, bk, cap)
            except qv_bytes.InfeasibleBudget:
                skipped.append(dict(D=D, mini=m, p=p, pca_dim=dims, buckets=bk, max_regions=cap))
                continue
            name = tag(D, m, p, dims, bk, cap) + f"_q{a.max_queries}"
            extra = ["--D", str(D), "--mini", str(m), "--p", str(p), "--pca-dim", str(dims), "--buckets", str(bk),
                     "--max-queries", str(a.max_queries), "--det"]
            jobs.append((w, b, name, extra + charge + (["--max-regions", str(cap)] if cap else [])))
        (RES / w / f"b{b}" / "infeasible_caps.json").write_text(json.dumps(skipped, indent=1))
        if not any(j[0] == w and j[1] == b for j in jobs):
            sys.exit(f"{c}: every setting is infeasible at this budget")
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: _run(*j), jobs))
    if not qv_sweep.summary(a.cells):
        sys.exit("no QVCache runs finished")


if __name__ == "__main__":
    main()
