"""Best passing Aker / Proximity+ run per scaling cell from the stored tuning runs (read-only on S3).

Rule: best hit rate among full-stream runs with retention >= T - 0.01 and logical bytes <= 1.01 x budget;
none passing: the run with the highest retention (drawn with a cross).
"""
import json
import re
from pathlib import Path

import aker_bytes as ab
import data_v2 as D

ROUND = {1_000_000: "u083b2-scale-baselines-1m", 3_000_000: "u092-scale-baselines-3m",
         30_000_000: "u087e-scale-baselines-30m", 100_000_000: "u087g-scale-pool-100m"}
INST = {1_000_000: "spacev-on-triviaqa", 3_000_000: "spacev-on-laion", 30_000_000: "spacev-on-spacev",
        100_000_000: "spacev-on-spacev"}
DIM, COORD, K, FLOOR, LIMIT = 100, 1, 10, 0.89, 1.01
LISTING = Path(__file__).resolve().parent / "scale_pick_listing.json"
_LISTED = json.loads(LISTING.read_text()) if LISTING.exists() else {}


def _list(prefix):
    """key listing of a prefix, cached in scale_pick_listing.json (the staging scripts run with S3 blocked)"""
    if prefix not in _LISTED:
        pg = D.s3().get_paginator("list_objects_v2")
        _LISTED[prefix] = [o["Key"] for page in pg.paginate(Bucket=D.BUCKET, Prefix=prefix) for o in page.get("Contents", [])]
        LISTING.write_text(json.dumps(_LISTED))
    return _LISTED[prefix]


def candidates(w, b, n):
    """full-stream run files of the cell: trace_b<b> and its pool reruns (trace_b<b>_pool<i>) in the cell's round"""
    cell = f"spacev-aker-{w}-n{n}"
    rnd = ROUND[n]
    pre = f"{D.P}{rnd}/{INST[n]}/aker_tune/aker_tune_diskann/{cell}/"
    rx = re.compile(rf"{re.escape(pre)}(trace_b{re.escape(b)}(?:_pool\d+)?)/((?:init|prox)[^/]*)\.json$")
    out = []
    for k in _list(pre):
        m = rx.match(k)
        if m:
            out.append((m.group(1), m.group(2), k))
    return out


def evaluate(w, b, n, mode):
    budget_bytes = float(b) * n * DIM * COORD
    rows = []
    for var, name, key in candidates(w, b, n):
        if (mode == "prox") != name.startswith("prox"):
            continue
        r = D.jget(key)
        used = ab.bytes_of(ab.parse_status(r["status"]), DIM, COORD, K, mode == "aker")
        log = r["log"]
        rows.append(dict(variant=var, run=name, hit=r["summary"]["hit_rate"], ret=r["summary"]["retention_vs_backend"],
                         charge=used / budget_bytes, queries=r["summary"]["queries"], t0=log[0]["t"], t1=log[-1]["t"],
                         warmup=r["args"].get("warmup"), key=key.replace(D.P, "")))
    return rows


def pick(w, b, n, mode):
    rows = evaluate(w, b, n, mode)
    ok = [r for r in rows if r["ret"] >= FLOOR and r["charge"] <= LIMIT]
    best = max(ok, key=lambda r: r["hit"]) if ok else max(rows, key=lambda r: r["ret"])
    return dict(best, meets=bool(ok), runs=len(rows))
