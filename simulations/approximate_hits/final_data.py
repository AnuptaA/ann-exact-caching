"""Readers for the final-run outputs: one record per ogreedy.json (accuracy, memory, timing, series) and small helpers.

Run directories are named <cell>_<arm>[_timed]_s<seed> and hold ogreedy.json (see scripts/rounds/common.py). Records are
plain dicts so figure scripts can also read hand-made or baseline tables with the same keys.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

T = 0.9
WINDOW = 5000
CELL = r"(?:spacev-aker|triviaqa-ip)-\d(?:\.\d+)?|rc-diffusiondb|medrag-ip-100k"
RUN_NAME = re.compile(rf"^(?P<cell>{CELL})_(?P<arm>.+?)_s(?P<seed>\d+)$")
STAGES = ("knn", "balls", "shell", "model", "serve")


def parse_run_name(name):
    """(cell, arm, timed, seed) from a run directory name, or None."""
    m = RUN_NAME.match(name)
    if m is None:
        return None
    arm = m["arm"]
    timed = arm.endswith("_timed")
    return m["cell"], arm[: -len("_timed")] if timed else arm, timed, int(m["seed"])


def post_warmup(log, args):
    warm = args.get("warmup") or 0
    return [b for b in log if b["t"] > warm] or log


def windows(log, args, size=WINDOW):
    """Per window of about `size` queries, plus the shorter last window: (end t, hit rate, recall of hits against the labels,
    audited recall estimate or nan, recall of hits against the exact ranking)."""
    out = []
    n = s = a = 0
    rec = exact = aud = 0.0
    for b in post_warmup(log, args):
        n += b["n"]
        s += b["served"]
        rec += b["served_retention_sum"]
        exact += b["served_retention_exact_sum"]
        a += b.get("audited_served", 0)
        aud += b.get("audited_retention_sum", 0.0)
        if n >= size:
            out.append((b["t"], s / n, rec / s if s else 1.0, aud / a if a else float("nan"), exact / s if s else 1.0))
            n = s = a = 0
            rec = exact = aud = 0.0
    if n:
        out.append((b["t"], s / n, rec / s if s else 1.0, aud / a if a else float("nan"), exact / s if s else 1.0))
    return out


def run_record(path):
    r = json.loads(Path(path).read_text())
    args, log = r["args"], r["log"]
    post = post_warmup(log, args)
    n = sum(b["n"] for b in post)
    served = sum(b["served"] for b in post)
    rec = sum(b["served_retention_sum"] for b in post) / max(served, 1)
    rec_exact = sum(b["served_retention_exact_sum"] for b in post) / max(served, 1)
    wins = windows(log, args)
    late = log[len(log) // 2:]
    last = log[-1]
    rec_row = dict(
        path=str(path), budget=args["budget"], target=args.get("target", T), n=n, hit=served / max(n, 1), recall=rec,
        recall_exact=rec_exact, windows=len(wins), below=sum(w[2] < args.get("target", T) for w in wins),
        below_exact=sum(w[4] < args.get("target", T) for w in wins),
        p=float(np.mean([b["p"] for b in late])), entries=float(np.mean([b["entries"] for b in late])),
        charged=last.get("charged_bytes") or {}, aux=last.get("aux_bytes") or {},
        shell_code=args.get("core_shell_code"), bits=args.get("bits"),
        series=[dict(t=w[0], hit=w[1], recall=w[2], audited=w[3], recall_exact=w[4]) for w in wins],
        maint_cpu_s=[m.get("repop_cpu_s", 0.0) for m in (r.get("cost", {}).get("maint") or [])],
        maint_ms_per_query=(r.get("maintenance_cpu") or {}).get("ms_per_query"),
        ex_wall_s=[b.get("ex_wall_s", 0.0) for b in log],
        ex_changed=sum(b.get("ex_added", 0) + b.get("ex_evicted", 0) for b in log),
        updates=r.get("cost", {}).get("updates") or [],
        batches=len(log))
    t = r.get("timing")
    if t:
        dt = np.asarray(t["dt_ms"], float)
        rec_row.update(lat_ms=float(np.mean(t["lat_ms"])), hit_timed=float(t["hit_rate_timed"]), decision_mean_ms=float(dt.mean()),
                       decision_p99_ms=float(np.percentile(dt, 99)), stage_ms={k: float(v) for k, v in t["stage_ms"].items()},
                       cache_ms=float(np.mean(t["lat_ms"])))
    return rec_row


def collect(root, rounds=None):
    """All run records under root (root/<dataset>/<run>/ogreedy.json or root/<run>/ogreedy.json), with name fields."""
    root = Path(root)
    recs = []
    for f in sorted(root.glob("**/ogreedy.json")):
        parsed = parse_run_name(f.parent.name)
        if parsed is None:
            continue
        cell, arm, timed, seed = parsed
        recs.append(dict(run_record(f), cell=cell, arm=arm, timed=timed, seed=seed))
    return recs


def seed_mean(recs, keys=("hit", "recall")):
    """One record per (cell, arm, budget, timed): mean over seeds of keys, sum of windows, min recall across seeds."""
    groups = defaultdict(list)
    for r in recs:
        groups[(r["cell"], r["arm"], r["budget"], r["timed"])].append(r)
    out = []
    for (cell, arm, budget, timed), g in sorted(groups.items()):
        row = dict(cell=cell, arm=arm, budget=budget, timed=timed, seeds=sorted(r["seed"] for r in g))
        for k in keys:
            row[k] = float(np.mean([r[k] for r in g]))
        row["min_recall"] = min(r["recall"] for r in g)
        row["recall_exact"] = float(np.mean([r["recall_exact"] for r in g]))
        row["below_exact"] = sum(r["below_exact"] for r in g)
        row["below"] = sum(r["below"] for r in g)
        row["windows"] = sum(r["windows"] for r in g)
        out.append(row)
    return out


def latency_mean(lat_path):
    """Mean of a DiskANN per-query latency file (.npy, seconds), in ms."""
    return 1e3 * float(np.mean(np.load(lat_path)))


def load_json(path):
    return json.loads(Path(path).read_text())


def perf_records(timed, lat_means, arm="final"):
    """Latency records from timed runs of ReCal: the DiskANN-alone mean per cell and ReCal's composed mean per cell and budget.

    lat_means maps cell -> DiskANN mean latency (ms), e.g. from latency_mean(timing_v6/<cell>/backend_s50_lat.npy).
    """
    out = []
    for r in timed:
        if not r["timed"] or r["arm"] != arm or r["seed"] != 0 or "lat_ms" not in r:
            continue
        out.append(dict(cell=r["cell"], budget=r["budget"], arm="none", lat_ms=lat_means[r["cell"]]))
        out.append(dict(cell=r["cell"], budget=r["budget"], arm="ours", lat_ms=r["lat_ms"], hit=r["hit_timed"]))
    return out
