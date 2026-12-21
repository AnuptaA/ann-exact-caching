#!/usr/bin/env python3
"""QVCache in front of pgvector (11-28): cells under results/qvcache_det_pg/<w>/b<b>/ for the official QVCache harness (qv_real.py),
identical to the DiskANN-era cells (results/qvcache_det) except that the backend answers are pgvector's (backends/<w>/pgvector.npz,
answer_0.95, saved as pgvector_answer.npy), and QVCache keeps its tuned setting (final.json; the setting's full-stream run is copied
only for its arguments). Then, with QV_RES=qvcache_det_pg:
  qv_det_final.py CELLS --timed            -> runs/timed_<setting>.json (the cache path timed per request)
  pg_qv_cells.py --fetch                   -> runs/fetch_<setting>.json, merged -> runs/timedf_<setting>.json (vector fetches per request)

  python3 simulations/approximate_hits/pgvector/pg_qv_cells.py [--fetch --workers 4]
"""
import os
import sys
import json
import shutil
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
REPO = Path(os.environ.get("RECAL_REPO", "/data/thesis"))
RES = REPO / "simulations/approximate_hits/results"
CELLS = [(w, b) for w in ("spacev-aker-0.6", "spacev-aker-0.99") for b in ("0.003", "0.01", "0.03", "0.1")]
ALL = ("spacev-aker-0.6", "spacev-aker-0.99", "triviaqa-ip-0.6", "triviaqa-ip-0.99", "rc-diffusiondb", "medrag-ip-100k")
BUDGETS = {"medrag-ip-100k": ("0.0001", "0.0003", "0.001", "0.003"), "triviaqa-ip-0.6": ("0.01", "0.1"), "triviaqa-ip-0.99": ("0.01", "0.1")}


def make(w, b):
    src, dst = RES / "qvcache_det" / w / f"b{b}", RES / "qvcache_det_pg" / w / f"b{b}"
    (dst / "runs").mkdir(parents=True, exist_ok=True)
    ans = RES / "backends" / w / "pgvector_answer.npy"
    if not ans.exists():
        np.save(ans, np.load(RES / "backends" / w / "pgvector.npz")["answer_0.95"])
    cell = json.loads((src / "cell.json").read_text())
    cell["top"] = "/ann/" + str(ans.relative_to(REPO))
    cell["backend"] = "pgvector"
    (dst / "cell.json").write_text(json.dumps(cell, indent=1))
    fin = json.loads((src / "final.json").read_text())
    (dst / "final.json").write_text(json.dumps(dict(fin, note="setting tuned on the exact backend (qvcache_det); pgvector answers"), indent=1))
    shutil.copy(src / "runs" / f"full_{fin['setting']}.json", dst / "runs" / f"full_{fin['setting']}.json")
    for f, to in ((RES / "qvcache_det" / w / "base_pca100k.bin", dst.parent / "base_pca100k.bin"), (src / "base_pca100k.bin", dst / "base_pca100k.bin")):
        if f.exists() and not to.exists():
            os.link(f, to)
    print("cell", dst, fin["setting"])


def fetch(w, b):
    import qv_fetch_runs as F
    d = RES / "qvcache_det_pg" / w / f"b{b}"
    tag = json.loads((d / "final.json").read_text())["setting"]
    timed, full = d / "runs" / f"timed_{tag}.json", d / "runs" / f"full_{tag}.json"
    if not timed.exists():
        print(f"{w} {b}: no timed run yet", flush=True)
        return
    F.run_in(d, f"fetch_{tag}", F.extra_of(json.loads(full.read_text())["args"]))
    F.merge(timed, d / "runs" / f"fetch_{tag}.json", d / "runs" / f"timedf_{tag}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--workloads", nargs="+", default=None, help="11-28: all, or names (default: the SPACEV cells)")
    a = ap.parse_args()
    if a.workloads:
        ws = ALL if a.workloads == ["all"] else a.workloads
        CELLS[:] = [(w, b) for w in ws for b in BUDGETS.get(w, ("0.003", "0.01", "0.03", "0.1"))]
    if not a.fetch:
        for w, b in CELLS:
            make(w, b)
        print(" ".join(f"{w}:{b}" for w, b in CELLS))
        return
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda c: fetch(*c), CELLS))


if __name__ == "__main__":
    main()
