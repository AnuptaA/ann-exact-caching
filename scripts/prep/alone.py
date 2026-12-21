#!/usr/bin/env python3
"""DiskANN alone: single-client latency of the workload's DiskANN backend with a given node cache, no cache in front.

Reproduces the "alone" arm of simulations/approximate_hits/eval_timing_backend.py without its --states argument (that script
reads the warm-up length from cache-run state files; prep has no cache runs). Everything else is the same:
  - search list L and beam width from results/backends/<prep>/diskann.json targets["0.95"] (effort, beam), index from its index_dir;
  - warm-up w = min(20000, len(stream) // 5), the default cold start of the cache runs (the states' "warmup");
  - timed requests: every --sample-every-th (50) request of stream[w:]; the --warm (200) requests before w are searched first, untimed;
  - eval_timing.open_diskann(index, nodes) and eval_timing.time_backend(ix, xs, k, L, beam, gap_ms) with k 10 and a 10 ms gap;
  - the timing_env quiet guard (--allow-busy, --wait-quiet, --max-other-cores) and its environment report;
  - output: JSON with "backend" = eval_timing.summary(lat) and the per-request latencies in <out stem>_lat.npy;
  - deep query (--k-deep, default 100, 0 = skip): the same requests searched with k = --k-deep at complexity max(L, k-deep), the
    path of a miss that fetches its deep list from DiskANN; "deep" = summary, latencies in backend_deep_lat.npy next to --out.
--nodes is a node count (eval_timing_backend's --node-cache; use node_cache.json's chosen nodes for the base node cache).
Run from the repository root with the DiskANN environment, on a quiet machine:

  PYTHONPATH=. .venv-ann/bin/python scripts/prep/alone.py --prep simulations/approximate_hits/results/online/medrag-ip-100k \
      --stream trace --nodes 28664 --out simulations/approximate_hits/results/timing_v6/medrag-ip-100k/backend_s50.json
"""
import sys, json, argparse
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
import numpy as np
RES = Path("simulations/approximate_hits/results")
ap = argparse.ArgumentParser()
ap.add_argument("--prep", required=True); ap.add_argument("--stream", default="trace")
ap.add_argument("--nodes", type=int, required=True); ap.add_argument("--out", required=True)
ap.add_argument("--index-dir", default=None, help="index folder to open (default: diskann.json's index_dir), e.g. the _tp5k links folder")
ap.add_argument("--k", type=int, default=10); ap.add_argument("--gap-ms", type=float, default=10.0)
ap.add_argument("--sample-every", type=int, default=50); ap.add_argument("--warm", type=int, default=200)
ap.add_argument("--k-deep", type=int, default=100, help="k of the deep query timed as well (0: not timed)")
from simulations.approximate_hits.timing_env import add_args, make_guard
add_args(ap); a = ap.parse_args()
guard = make_guard(a); guard.start()
from simulations.approximate_hits.eval_timing import open_diskann, time_backend, summary
from simulations.approximate_hits.prep_io import load_prep
prep = Path(a.prep)
_, q, _, _ = load_prep(prep)
stream = np.load(prep / "streams.npz")[a.stream]
w = min(20000, len(stream) // 5)
bk = json.loads((RES / "backends" / prep.name / "diskann.json").read_text())
L = int(bk["targets"]["0.95"]["effort"]); beam = int(bk["targets"]["0.95"].get("beam", bk.get("beam", 2)))
index = a.index_dir or bk.get("index_dir")
req = np.asarray(stream[w:], dtype=np.int64)
timed = np.flatnonzero((np.arange(len(req)) % a.sample_every) == 0)
qdtype = np.int8 if prep.name.startswith("spacev") else np.float32
xq = np.ascontiguousarray(q[req[timed]].astype(qdtype))
warm = np.ascontiguousarray(q[np.asarray(stream[max(0, w - a.warm):w], dtype=np.int64)].astype(qdtype))
ix = open_diskann(index, a.nodes)
time_backend(ix, warm, a.k, L, beam, a.gap_ms)
lat = time_backend(ix, xq, a.k, L, beam, a.gap_ms)
deep_lat = None
if a.k_deep:
    L_deep = max(L, a.k_deep)
    time_backend(ix, warm, a.k_deep, L_deep, beam, a.gap_ms)
    deep_lat = time_backend(ix, xq, a.k_deep, L_deep, beam, a.gap_ms)
guard.stop()
res = {"prep": prep.name, "stream": a.stream, "search_list": L, "beam": beam, "index": index, "k": a.k,
       "sample_every": a.sample_every, "gap_ms": a.gap_ms, "warmup": w, "n_timed": int(len(timed)),
       "node_cache": {"nodes": a.nodes}, "backend": dict(summary(lat)), "environment": guard.report()}
if deep_lat is not None:
    res["deep"] = {"k": a.k_deep, "complexity": L_deep, **summary(deep_lat)}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
np.save(str(Path(a.out).with_suffix("")) + "_lat.npy", lat)
if deep_lat is not None:
    np.save(str(Path(a.out).with_name("backend_deep_lat.npy")), deep_lat)
print(f"{prep.name} {a.stream} nodes {a.nodes}: mean {res['backend']['mean_ms']:.2f} ms  verdict {res['environment'].get('verdict')}")
