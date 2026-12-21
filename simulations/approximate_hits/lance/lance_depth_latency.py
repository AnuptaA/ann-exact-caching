#!/usr/bin/env python3
"""LanceDB single-client latency of the normal query and of deep queries at several limits R (backend timings for prep, Step 5c):
the tuned setting of results/backends/<w>-lance/lance.json (nprobes P, refine_factor F); the normal query is limit 10 refine F,
a deep query limit R refine max(1, ceil(10 F / R)) (lance_backend.deep_refine, the reference design's rule). Timed: every 50th request of the stream
after the warm-up (as lance_backend.py latency), 10 ms gap, the index cache warmed on the warm-up's requests first. Per query also
the object-store reads: LanceDB's I/O counters (io_stats_incremental of the table's dataset: read_iops / read_bytes) and, as a
cross-check, the bytes the process read (/proc/self/io rchar, sockets included).

  LANCE_INSTANCE_ROLE=1 LANCE_BUCKET=... LANCE_PREFIX=... /dev/shm/venv-lance/bin/python \
      simulations/approximate_hits/lance/lance_depth_latency.py --workload rc-diffusiondb --depths 10 20 50 100 128 200 500 --out DIR
"""
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from lance_backend import RES, Backend, prep_of, deep_refine     # noqa: E402


def rchar():
    with open("/proc/self/io") as f:
        return int(next(l for l in f if l.startswith("rchar")).split()[1])


def io_fields(st):
    if st is None:
        return {}
    if isinstance(st, dict):
        return {k: int(v) for k, v in st.items() if isinstance(v, (int, float))}
    return {k: int(getattr(st, k)) for k in ("read_iops", "read_bytes", "write_iops", "written_bytes") if hasattr(st, k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--depths", type=int, nargs="+", default=[10, 20, 50, 100, 128, 200, 500])
    ap.add_argument("--warm", type=int, default=1000)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--gap-ms", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    q, stream, truth = prep_of(a.workload)
    info = json.loads((RES / "backends" / f"{a.workload}-lance" / "lance.json").read_text())
    be = Backend(info["table"])
    ds = be.tbl.to_lance()
    io = getattr(ds, "io_stats_incremental", None)
    P, F = int(info["nprobes"]), int(info["refine_factor"])
    warm = min(20000, len(stream) // 5)
    timed = stream[warm:][np.arange(len(stream) - warm) % a.every == 0]
    t0 = time.time()
    for i in stream[max(0, warm - a.warm):warm]:
        be.search(q[i], 10, P, F)
    print(f"warm-up {a.warm} queries {time.time() - t0:.0f} s", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    queries = [("normal", 10, F)] + [(f"deep_R{R}", R, deep_refine(F, R)) for R in a.depths]
    res = {"workload": a.workload, "table": info["table"], "nprobes": P, "refine_factor": F, "warmup": warm, "n_timed": int(len(timed)),
           "gap_ms": a.gap_ms, "rule": "deep: limit R, refine max(1, ceil(10 refine / R))", "queries": {}}
    for name, k, f in queries:
        lat, iops, ibytes, rch, rec = [], [], [], [], []
        if io:
            io()
        for i in timed:
            time.sleep(a.gap_ms / 1e3)
            c0 = rchar()
            t1 = time.perf_counter()
            ids = be.search(q[i], k, P, f)
            lat.append(time.perf_counter() - t1)
            rch.append(rchar() - c0)
            st = io_fields(io()) if io else {}
            iops.append(st.get("read_iops", -1))
            ibytes.append(st.get("read_bytes", -1))
            rec.append(len(set(ids[:min(k, 10)].tolist()) & set(np.asarray(truth[i, :min(k, 10)]).tolist())) / min(k, 10))
        lat = np.asarray(lat)
        np.save(out / f"lat_{name}.npy", lat)
        r = {"limit": k, "refine_factor": f, "mean_ms": float(lat.mean() * 1e3), "p50_ms": float(np.percentile(lat, 50) * 1e3),
             "p99_ms": float(np.percentile(lat, 99) * 1e3), "n": int(len(lat)),
             "s3_read_iops_per_query": float(np.mean(iops)), "s3_read_bytes_per_query": float(np.mean(ibytes)),
             "process_rchar_bytes_per_query": float(np.mean(rch)), "recall_first10": float(np.mean(rec))}
        res["queries"][name] = r
        print(name, json.dumps(r), flush=True)
    (out / "lance_depth_latency.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
