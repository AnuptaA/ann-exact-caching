#!/usr/bin/env python3
"""S3 reads per query for the LanceDB queries of lance_depth_latency.py (Step 5c), counted on the dataset that runs the searches.
(lance_depth_latency.py read io_stats_incremental from tbl.to_lance(), a separate dataset object whose counters stay 0 while the
LanceDB table searches.) Here the searches go through one lance dataset opened with the same caches as lance_backend.connect()
(index cache LANCE_INDEX_CACHE_GB, default 12 GiB; metadata 1 GiB), the same query (nprobes P, refine F / deep_refine, limit k,
row ids only), the same warm-up requests; per query io_stats_incremental (read_iops = object-store requests, read_bytes).
Not timed (counts only); recall of the first 10 checks the results match the LanceDB path.

  LANCE_INSTANCE_ROLE=1 LANCE_BUCKET=... LANCE_PREFIX=... /dev/shm/venv-lance/bin/python \
      simulations/approximate_hits/lance/lance_s3_reads.py --workload rc-diffusiondb --every 400 --out DIR
"""
import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from lance_backend import RES, BUCKET, PREFIX, Backend, storage_options, prep_of, deep_refine, to_ids     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--depths", type=int, nargs="+", default=[10, 20, 50, 100, 128, 200, 500])
    ap.add_argument("--warm", type=int, default=1000)
    ap.add_argument("--every", type=int, default=400, help="count every Nth request after the warm-up")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import lance
    q, stream, truth = prep_of(a.workload)
    info = json.loads((RES / "backends" / f"{a.workload}-lance" / "lance.json").read_text())
    be = Backend(info["table"])                         # id map and vector padding only
    gb = float(os.environ.get("LANCE_INDEX_CACHE_GB", "12"))
    ds = lance.dataset(f"s3://{BUCKET}/{PREFIX}/{info['table']}.lance", storage_options=storage_options(),
                       index_cache_size_bytes=int(gb * 2 ** 30), metadata_cache_size_bytes=2 ** 30)
    P, F = int(info["nprobes"]), int(info["refine_factor"])

    def search(qv, k, f):
        nn = {"column": "vector", "q": be.vec(qv), "k": int(k), "nprobes": P, "metric": "l2"}
        if f:
            nn["refine_factor"] = int(f)
        r = ds.to_table(nearest=nn, columns=[], with_row_id=True)
        return to_ids(r.column("_rowid").to_numpy(), be.starts)

    warm = min(20000, len(stream) // 5)
    picked = stream[warm:][np.arange(len(stream) - warm) % a.every == 0]
    t0 = time.time()
    ds.io_stats_incremental()
    for i in stream[max(0, warm - a.warm):warm]:
        search(q[i], 10, F)
    st = ds.io_stats_incremental()
    print(f"warm-up {a.warm} queries {time.time() - t0:.0f} s, reads {st.read_iops} ({st.read_bytes / 2 ** 30:.2f} GiB)", flush=True)
    res = {"workload": a.workload, "table": info["table"], "nprobes": P, "refine_factor": F, "index_cache_gb": gb, "warmup": warm,
           "warm_queries": a.warm, "every": a.every, "n": int(len(picked)), "queries": {}}
    for name, k, f in [("normal", 10, F)] + [(f"deep_R{R}", R, deep_refine(F, R)) for R in a.depths]:
        iops, nbytes, rec = [], [], []
        for i in picked:
            ds.io_stats_incremental()
            ids = search(q[i], k, f)
            st = ds.io_stats_incremental()
            iops.append(st.read_iops)
            nbytes.append(st.read_bytes)
            rec.append(len(set(ids[:min(k, 10)].tolist()) & set(np.asarray(truth[i, :min(k, 10)]).tolist())) / min(k, 10))
        r = {"limit": k, "refine_factor": f, "s3_reads_per_query": float(np.mean(iops)), "s3_reads_p99": float(np.percentile(iops, 99)),
             "s3_bytes_per_query": float(np.mean(nbytes)), "recall_first10": float(np.mean(rec)), "n": len(iops)}
        res["queries"][name] = r
        print(name, json.dumps(r), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lance_s3_reads.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
