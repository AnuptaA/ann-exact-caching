#!/usr/bin/env python3
"""QVCache's vector fetches for the throughput replays (11-27). On every miss QVCache fetches the answer vectors it inserts from the
backend (fetch_vectors_by_ids in its code); the replays charged it nothing for them while ours pays one SSD read per vector it caches.
qv_real.py now counts the fetches per request. The deterministic build replays the same hit / miss sequence, so an untimed rerun of
each replayed setting gives the per-request fetch counts of the timed run, which keeps its measured cache-path times:

  final cells  qvcache_det/<w>/b<b>/runs/fetch_<tag>.json (+ .perq.npz), merged -> runs/timedf_<tag>.json (the timed run + timing.fetched)
  drift        drift_base/<w>/<stream>/qvcache/runs/fetch_qv.json, merged -> runs/qvf.json

The merge checks that the two runs' hit sequences agree request by request (they must: deterministic build, same input).

  QV_DIR=$HOME/third_party/qvcache-det QV_PCA_SAMPLE_RATE=10 QV_CPUSET=44-59 python3 simulations/approximate_hits/qv_fetch_runs.py [--workers 8]
"""
import os
import sys
import json
import argparse
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
REPO = Path("/local/home/jialind/ann-exact-caching")
RES = REPO / "simulations/approximate_hits/results"
QV = Path(os.environ.get("QV_DIR", "/local/home/jialind/third_party/qvcache-det"))
FINAL = ([("spacev-aker-0.6", b) for b in ("0.01", "0.1")] + [("spacev-aker-0.99", b) for b in ("0.01", "0.1")] +
         [("triviaqa-ip-0.6", b) for b in ("0.01", "0.1")] + [("triviaqa-ip-0.99", b) for b in ("0.01", "0.1")] +
         [("medrag-ip-100k", b) for b in ("0.0003", "0.001", "0.003")] + [("rc-diffusiondb", b) for b in ("0.003", "0.01", "0.03", "0.1")])
DRIFT = [("spacev-aker-0.6", "multishift"), ("triviaqa-ip-0.6", "shift"), ("rc-diffusiondb", "shift"), ("medrag-ip-100k", "shift")]


def extra_of(args):
    return ["--D", str(args["D"]), "--mini", str(args["mini"]), "--p", str(args["p"]), "--pca-dim", str(args["pca_dim"]),
            "--buckets", str(args["buckets"]), "--memory-L", str(args.get("memory_L", 128)),
            "--strategy", args.get("strategy", "SEQUENTIAL_LRU_ADAPTIVE"), "--det"] + \
           (["--capacity", str(args["capacity"])] if args.get("capacity") else [])


def run_in(cell_dir, name, extra):
    out = cell_dir / "runs" / f"{name}.json"
    if out.exists():
        return
    cmd = ["docker", "run", "--rm"] + (["--cpuset-cpus", os.environ["QV_CPUSET"]] if os.environ.get("QV_CPUSET") else []) + \
          ["-e", "QV_PCA_SAMPLE_RATE=" + os.environ.get("QV_PCA_SAMPLE_RATE", "10"), "--network", "none",
           "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{QV}:/qv", "-v", f"{REPO}:/ann:ro", "-v", f"{cell_dir}:/out", "-w", "/out",
           "qvcache-vldb26", "python3.10", "/ann/simulations/approximate_hits/qv_real.py", "--cell", "/out/cell.json",
           "--out", f"/out/runs/{name}.json"] + extra
    with open(cell_dir / "runs" / f"{name}.log", "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)


def merge(timed_f, fetch_f, out_f):
    t = json.loads(Path(timed_f).read_text())
    z = np.load(Path(fetch_f).with_suffix(".perq.npz"))
    w = int(json.loads((Path(timed_f).parent.parent / "cell.json").read_text())["warmup"])
    h_t = np.asarray(t["timing"]["hit"], bool)
    h_f = np.asarray(z["hits"][w:w + len(h_t)], bool)
    if len(h_f) != len(h_t) or (h_f != h_t).any():
        print(f"MISMATCH {timed_f}: {int((h_f != h_t).sum()) if len(h_f) == len(h_t) else 'length'} requests differ", flush=True)
        return False
    t["timing"]["fetched"] = np.asarray(z["fetched"][w:w + len(h_t)], np.int64).tolist()
    t["fetch_source"] = str(fetch_f)
    Path(out_f).write_text(json.dumps(t))
    print(f"wrote {out_f}: {int(np.sum(t['timing']['fetched']))} vectors fetched over {len(h_t)} requests", flush=True)
    return True


def final_cell(w, b, target=0.9, root="qvcache_det"):
    d = RES / root / w / f"b{b}"
    fin = json.loads((d / ("final.json" if abs(target - 0.9) < 1e-9 else f"final_T{target:g}.json")).read_text())
    tag = fin["setting"]
    timed, full = d / "runs" / f"timed_{tag}.json", d / "runs" / f"full_{tag}.json"
    if not timed.exists():
        print(f"{w} {b}: no timed run {timed.name}", flush=True)
        return
    run_in(d, f"fetch_{tag}", extra_of(json.loads(full.read_text())["args"]))
    merge(timed, d / "runs" / f"fetch_{tag}.json", d / "runs" / f"timedf_{tag}.json")


def drift_cell(w, st):
    d = RES / "drift_base" / w / st / "qvcache"
    qv = d / "runs" / "qv.json"
    if not qv.exists():
        return
    run_in(d, "fetch_qv", extra_of(json.loads(qv.read_text())["args"]))
    merge(qv, d / "runs" / "fetch_qv.json", d / "runs" / "qvf.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--target", type=float, default=0.9, help="11-30, T sweep: the setting chosen for this target (final_T<T>.json)")
    ap.add_argument("--cells", nargs="*", default=None, help="11-30: only these w:b cells (default: the final cells and drift streams)")
    ap.add_argument("--root", default="qvcache_det", help="11-30: the cells' folder (vary k: qvcache_det_k<k>)")
    a = ap.parse_args()
    with ThreadPoolExecutor(a.workers) as ex:
        if a.cells is not None:
            fs = [ex.submit(final_cell, *c.split(":"), a.target, a.root) for c in a.cells]
        else:
            fs = [ex.submit(final_cell, w, b) for w, b in FINAL] + [ex.submit(drift_cell, w, st) for w, st in DRIFT]
        for f in fs:
            f.result()


if __name__ == "__main__":
    main()
