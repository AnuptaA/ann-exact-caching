"""Baseline runs that need more than one command line.

  python scripts/rounds/baseline_runs.py qv-drift --cell C --budget B --stream S --out DIR --prep P --backend-file F [--warmup N] [--max-queries N] [--qv-res DIR]

qv-drift runs the QVCache build (docker image qvcache-vldb26, deterministic, timed) on a drift stream with the setting tuned on the
stationary trace by Phase 7. Inputs from Phase 7, under RES/qvcache_det/<cell>/b<budget>/: cell.json, final.json,
runs/full_<setting>.json (its args), and base_pca100k.bin (the PCA sample) when present. Writes DIR/runs/qv.json (+ qv.perq.npz)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("RECAL_REPO", "/data/thesis"))
RES = Path(os.environ.get("RECAL_RES", "simulations/approximate_hits/results"))
QV_DIR = Path(os.environ.get("QV_DIR", Path.home() / "third_party" / "qvcache-det"))
QV_CPUSET = os.environ.get("QV_CPUSET", "0-15")


def need(path):
    if not path.exists():
        sys.exit(f"missing {path}: written by the Phase 7 QVCache tuning")
    return path


def qv_cell(a, out):
    src = REPO / RES / a.qv_res / a.cell / f"b{a.budget:g}"
    base = json.loads(need(src / "cell.json").read_text())
    fin = json.loads(need(src / "final.json").read_text())
    full = json.loads(need(src / "runs" / f"full_{fin['setting']}.json").read_text())["args"]
    stream = np.load(REPO / a.prep / "streams.npz")[a.stream]
    np.save(out / "stream.npy", stream)
    answers = np.load(REPO / a.backend_file)[f"answer_{a.backend_target}"]
    np.save(out / "top_backend.npy", np.ascontiguousarray(answers))
    pca = src / "base_pca100k.bin"                 # the PCA sample of the tuned runs, when they left one
    if pca.exists() and not (out / pca.name).exists():
        shutil.copy(pca, out / pca.name)
    warmup = a.warmup or min(20000, len(stream) // 5)
    cell = dict(base, stream="/out/stream.npy", top="/out/top_backend.npy", warmup=int(warmup),
                budget=int(round(a.budget * base["n_db"])), budget_frac=a.budget, drift_stream=a.stream)
    (out / "cell.json").write_text(json.dumps(cell, indent=1))
    (out / "setting.txt").write_text(fin["setting"] + "\n")
    return full


def qv_drift(a):
    out = Path(a.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    args = qv_cell(a, out)
    extra = ["--D", str(args["D"]), "--mini", str(args["mini"]), "--p", str(args["p"]), "--pca-dim", str(args["pca_dim"]),
             "--buckets", str(args["buckets"]), "--memory-L", str(args.get("memory_L", 128)),
             "--strategy", args.get("strategy", "SEQUENTIAL_LRU_ADAPTIVE"), "--det"] + ([] if a.untimed else ["--timed"])
    for key in ("max_regions", "capacity", "regions_charged"):
        if args.get(key):
            extra += [f"--{key.replace('_', '-')}", str(args[key])]
    if a.max_queries:
        extra += ["--max-queries", str(a.max_queries)]
    cmd = ["docker", "run", "--rm", "--cpuset-cpus", QV_CPUSET, "-e", "QV_PCA_SAMPLE_RATE=10", "--network", "none",
           "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{QV_DIR}:/qv", "-v", f"{REPO}:/ann:ro", "-v", f"{out}:/out",
           "-w", "/out", "qvcache-vldb26", "python3.10", "/ann/simulations/approximate_hits/qv_real.py", "--cell", "/out/cell.json",
           "--out", "/out/runs/qv.json"] + extra
    with open(out / "runs" / "qv.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        sys.exit(f"qv_real.py failed (rc {rc}); see {out / 'runs' / 'qv.log'}")
    need(out / "runs" / "qv.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("qv-drift")
    q.add_argument("--cell", required=True)
    q.add_argument("--budget", type=float, required=True)
    q.add_argument("--stream", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--prep", required=True)
    q.add_argument("--backend-file", required=True)
    q.add_argument("--backend-target", default="0.95")
    q.add_argument("--warmup", type=int, default=None)
    q.add_argument("--max-queries", type=int, default=0)
    q.add_argument("--untimed", action="store_true", help="hit rate and recall only")
    q.add_argument("--qv-res", default="qvcache_det", help="the tuning runs' folder under RES (Phase 7: baseline_settings.qv_res())")
    a = ap.parse_args()
    qv_drift(a)


if __name__ == "__main__":
    main()
