#!/usr/bin/env python3
"""Foreground slowdown from background deep-list fetches (LanceDB, one cell): foreground clients issue the normal query one at a
time (10 ms gap, as lance_depth_latency.py), alone and then while each foreground query also starts, with probability equal to
the miss share, a deep query (limit R, refine max(1, ceil(10 refine / R))) on a background pool, never waited for. The same
foreground queries are used in every phase.

  LANCE_INSTANCE_ROLE=1 LANCE_BUCKET=... LANCE_PREFIX=... /dev/shm/venv-lance/bin/python \
      simulations/approximate_hits/lance/lance_bg_check.py --workload triviaqa-ip-0.6 --miss-share 0.704 --out DIR
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from lance_backend import RES, Backend, deep_refine, prep_of     # noqa: E402


def foreground(be, q, queries, P, F, gap_s, issue_deep, pool, deep_log):
    lat = []
    for i, deep in queries:
        time.sleep(gap_s)
        if issue_deep and deep:
            pool.submit(background, be, q[i], issue_deep, P, deep_log)
        t0 = time.perf_counter()
        be.search(q[i], 10, P, F)
        lat.append(time.perf_counter() - t0)
    return lat


def background(be, vec, deep, P, deep_log):
    t0 = time.perf_counter()
    be.search(vec, deep["R"], P, deep["refine"])
    deep_log.append(time.perf_counter() - t0)


def run_phase(be, q, plans, P, F, gap_s, deep, workers):
    """plans: one list of (query index, starts deep fetch) per foreground client."""
    deep_log, lats = [], [None] * len(plans)
    pool = ThreadPoolExecutor(workers)

    def client(k):
        lats[k] = foreground(be, q, plans[k], P, F, gap_s, deep, pool, deep_log)

    threads = [threading.Thread(target=client, args=(k,)) for k in range(len(plans))]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    pool.shutdown(wait=True)
    lat = np.concatenate([np.asarray(x) for x in lats])
    return lat, deep_log, wall


def summarize(lat, deep_log, wall):
    out = {"n": int(len(lat)), "mean_ms": float(lat.mean() * 1e3), "p50_ms": float(np.percentile(lat, 50) * 1e3),
           "p99_ms": float(np.percentile(lat, 99) * 1e3), "wall_s": float(wall), "deep_started": len(deep_log)}
    if deep_log:
        out["deep_mean_ms"] = float(np.mean(deep_log) * 1e3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--miss-share", type=float, required=True)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--n", type=int, default=400, help="foreground queries per client and phase")
    ap.add_argument("--reps", type=int, default=3, help="alone / with-deep pairs after the warm-up pass")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--warm", type=int, default=1000)
    ap.add_argument("--gap-ms", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    q, stream, _ = prep_of(a.workload)
    info = json.loads((RES / "backends" / f"{a.workload}-lance" / "lance.json").read_text())
    be = Backend(info["table"])
    P, F = int(info["nprobes"]), int(info["refine_factor"])
    deep = {"R": a.depth, "refine": deep_refine(F, a.depth)}
    warm = min(20000, len(stream) // 5)
    rng = np.random.default_rng(0)
    for i in stream[max(0, warm - a.warm):warm]:
        be.search(q[i], 10, P, F)
    res = {"workload": a.workload, "table": info["table"], "nprobes": P, "refine_factor": F, "deep": deep,
           "miss_share": a.miss_share, "gap_ms": a.gap_ms, "bg_workers": a.workers, "runs": {}}
    for clients in a.clients:
        picks = stream[warm:][rng.choice(len(stream) - warm, clients * a.n, replace=False)]
        flags = rng.random(clients * a.n) < a.miss_share
        plans = [list(zip(picks[k * a.n:(k + 1) * a.n].tolist(), flags[k * a.n:(k + 1) * a.n].tolist())) for k in range(clients)]
        row = {"rounds": []}
        run_phase(be, q, plans, P, F, a.gap_ms / 1e3, None, a.workers)      # warm-up pass over the same queries, discarded
        for rep in range(a.reps):
            pair = {}
            for phase, d in (("alone", None), ("with_deep", deep)):
                lat, log, wall = run_phase(be, q, plans, P, F, a.gap_ms / 1e3, d, a.workers)
                pair[phase] = summarize(lat, log, wall)
                print(clients, rep, phase, json.dumps(pair[phase]), flush=True)
            pair["slowdown_mean"] = pair["with_deep"]["mean_ms"] / pair["alone"]["mean_ms"]
            pair["slowdown_p99"] = pair["with_deep"]["p99_ms"] / pair["alone"]["p99_ms"]
            row["rounds"].append(pair)
        row["slowdown_mean"] = float(np.mean([r["slowdown_mean"] for r in row["rounds"]]))
        row["slowdown_p99"] = float(np.mean([r["slowdown_p99"] for r in row["rounds"]]))
        res["runs"][f"clients{clients}"] = row
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lance_bg_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
