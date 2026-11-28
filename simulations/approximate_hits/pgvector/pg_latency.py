#!/usr/bin/env python3
"""pgvector-alone latency per request (11-28), the pgvector counterpart of eval_timing_backend.py's DiskANN-alone arm: every
--sample-every-th request after the warm-up (by stream position, the requests the timed cache runs charge), one query at a time on one
connection, --gap-ms between queries, at the tuned hnsw.ef_search (backends/<w>/pgvector.json). Run with pg_container.sh MODE=serve
(the Aker paper's memory-constrained deployment) on a quiet machine (or under /tmp/mx/quiet_tp.sh, which pauses the other jobs). Also times the deeper searches a cache issues on a miss
(--deep-k: ours' admission list, LIMIT k at ef_search max(tuned, k)).

-> results/timing_pg/<w>/backend_s<every>_lat.npy (seconds, LIMIT 10) and backend_s<every>_deep<k>_lat.npy, plus backend_s<every>.json

  .venv-pg/bin/python simulations/approximate_hits/pgvector/pg_latency.py --prep simulations/approximate_hits/results/online/spacev-aker-0.6 \
      --table spacev --deep-k 100
"""
import os
import json
import time
import argparse
from pathlib import Path

import numpy as np
import psycopg

PGV = Path("/local/home/jialind/pgv")
RES = Path("simulations/approximate_hits/results")


def lit(v):
    return "[" + ",".join("%.9g" % x for x in v.tolist()) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--stream", default="trace")
    ap.add_argument("--warmup", type=int, default=20000)
    ap.add_argument("--sample-every", type=int, default=50)
    ap.add_argument("--gap-ms", type=float, default=10.0)
    ap.add_argument("--warm", type=int, default=2000, help="untimed requests first (the warm-up's queries: fills the OS cache)")
    ap.add_argument("--deep-k", type=int, nargs="*", default=[100])
    ap.add_argument("--out-root", default="timing_pg", help="11-28: results/<out-root>/<w>/ (another pgvector configuration)")
    ap.add_argument("--prewarm", action="store_true", help="11-28: load the table's HNSW index into shared buffers first (pg_prewarm)")
    ap.add_argument("--n-max", type=int, default=0, help="time only the first N sampled requests (0 = all)")
    a = ap.parse_args()
    prep = Path(a.prep)
    w = prep.name
    info = json.loads((RES / "backends" / w / "pgvector.json").read_text())
    ef = int(info["ef_search"])
    q = np.load(prep / "q.npy", mmap_mode="r")
    stream = np.load(prep / "streams.npz")[a.stream]
    pos = np.arange(a.warmup, len(stream), a.sample_every)
    if a.n_max:
        pos = pos[:a.n_max]
    out = RES / a.out_root / w
    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get("QUIET_FLAG"):          # under /tmp/mx/quiet_tp.sh: every other simulator job pauses from now on
        Path(os.environ["QUIET_FLAG"]).touch()
        time.sleep(12)
    c = psycopg.connect(host=str(PGV / "sock"), user="postgres", dbname="postgres", autocommit=True)
    c.execute("SET enable_seqscan = off")
    c.execute("SET max_parallel_workers_per_gather = 0")
    if a.prewarm:
        c.execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm")
        t0 = time.time()
        nb = c.execute(f"SELECT pg_prewarm('{a.table}_hnsw')").fetchone()[0]
        print(f"prewarmed {nb} index blocks in {time.time() - t0:.0f} s", flush=True)
    res = {"workload": w, "table": a.table, "ef_search": ef, "sample_every": a.sample_every, "gap_ms": a.gap_ms, "n": int(len(pos)),
           "settings": {k: c.execute(f"SHOW {k}").fetchone()[0] for k in ("shared_buffers", "work_mem", "jit")}}
    warm = stream[max(0, a.warmup - a.warm):a.warmup]
    for limit, e in [(10, ef)] + [(k, max(ef, k)) for k in a.deep_k]:
        c.execute(f"SET hnsw.ef_search = {e}")
        sql = f"SELECT id FROM {a.table} ORDER BY embedding <-> %s::vector LIMIT {limit}"
        for qi in warm:
            c.execute(sql, (lit(np.asarray(q[qi], np.float32)),), prepare=True).fetchall()
        lat = np.empty(len(pos))
        for j, p in enumerate(pos):
            v = lit(np.asarray(q[stream[p]], np.float32))
            t0 = time.perf_counter()
            c.execute(sql, (v,), prepare=True).fetchall()
            lat[j] = time.perf_counter() - t0
            time.sleep(a.gap_ms / 1e3)
        name = f"backend_s{a.sample_every}_lat.npy" if limit == 10 else f"backend_s{a.sample_every}_deep{limit}_lat.npy"
        np.save(out / name, lat)
        res[f"limit{limit}"] = {"ef_search": e, "mean_ms": 1e3 * float(lat.mean()), "p50_ms": 1e3 * float(np.median(lat)),
                                "p99_ms": 1e3 * float(np.percentile(lat, 99)), "file": str(out / name)}
        print(w, f"LIMIT {limit} ef_search {e}:", {k: round(v, 3) for k, v in res[f'limit{limit}'].items() if k.endswith('ms')}, flush=True)
    (out / f"backend_s{a.sample_every}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
