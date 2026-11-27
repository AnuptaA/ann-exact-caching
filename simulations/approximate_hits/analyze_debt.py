#!/usr/bin/env python3
"""Tables for the debt-technique experiments (debt_jobs.py, 11-27), from the per-batch logs (batches of 1,000 queries after the warm-up).

Per run:
  hit, ret          hit rate over all logged queries; mean retention of the hits (share of the backend's top-10 returned)
  per phase         the same per phase of the stream (drift runs) or before / during / after the data change (data runs)
  low batches       batches with at least 20 hits whose retention is below 0.9 (one batch of ~150 hits has a standard error of ~0.015,
                    so single batches at 0.88-0.89 are noise level); below 0.85 counted separately
  shortfall         sum over batches of (0.9 - batch retention) x hits, where positive: hits' worth of missing retention, in "hits"
                    (100 hits at 0.8 = 10)
  stops / held      batches the cache served nothing (debt reached the budget, or a hold)
  max debt          largest debt reached (budget 60), as the technique measured it from audits
  true debt         the same running total from every hit's true retention (batch granularity, reset at a held batch): what the
                    promise "between two stops, total damage <= budget" is about; for runs without the technique, what it would
                    have been

  python3 simulations/approximate_hits/analyze_debt.py drift|data|steady
"""
import sys
import json
import glob
from pathlib import Path

import numpy as np

RES = Path("simulations/approximate_hits/results")
T = 0.9


def load(d):
    f = Path(d) / "ogreedy.json"
    if not (Path(d) / "DONE").exists() or not f.exists():
        return None
    return json.loads(f.read_text())


def batches(r):
    L = r["log"]
    t = np.array([b["t"] for b in L])
    n = np.array([b["n"] for b in L])
    s = np.array([b["served"] for b in L])
    rs = np.array([b["served_retention_sum"] for b in L])
    held = np.array([bool(b.get("held", False)) for b in L])
    debt = np.array([float(b.get("debt", 0.0)) for b in L])
    return t, n, s, rs, held, debt


def stats(t, n, s, rs, held, debt, m=None):
    m = np.ones(len(t), bool) if m is None else m
    S, N = s[m].sum(), n[m].sum()
    ret_b = np.where(s > 0, rs / np.maximum(s, 1), np.nan)
    ok = m & (s >= 20)
    short = np.clip(T - ret_b, 0, None) * s
    # true debt: the same running total the debt technique estimates from audits, from every hit's true retention, at batch
    # granularity: D = max(0, D + sum over the batch's hits of (T - retention)); its largest value
    d_, dmax = 0.0, 0.0
    for i in np.flatnonzero(m):
        d_ = max(0.0, d_ + T * s[i] - rs[i])
        dmax = max(dmax, d_)
        if held[i]:
            d_ = 0.0
    return {"hit": S / max(N, 1), "ret": rs[m].sum() / max(S, 1), "low": int((ok & (ret_b < T)).sum()),
            "low85": int((ok & (ret_b < 0.85)).sum()), "short": float(np.nansum(short[ok])), "held": int((m & held).sum()),
            "max_debt": float(debt[m].max()) if m.any() else 0.0, "true_debt": dmax, "batches": int(m.sum())}


def fmt(x):
    return (f"hit {100 * x['hit']:5.1f}%  ret {x['ret']:.3f}  low {x['low']:2d} (<.85: {x['low85']:2d})  short {x['short']:6.1f}  "
            f"held {x['held']:2d}  maxdebt {x['max_debt']:5.1f}  truedebt {x['true_debt']:6.1f}")


def phases(w, st, t):
    z = np.load(RES / "online" / w / "streams.npz")
    ph = z["phase_multishift"] if st == "multishift" else (z["phase_shift"] if "phase_shift" in z.files else z["phase"])
    # a batch belongs to the phase of its last query
    return ph[np.minimum(t - 1, len(ph) - 1)]


def drift():
    for top in ("drift_v5_timed", "drift_v5"):
        for wdir in sorted(glob.glob(str(RES / top / "*" / "*"))):
            w, st = Path(wdir).parent.name, Path(wdir).name
            if st == "oracle":
                continue
            print(f"== {top} {w} {st}")
            for v in sorted(glob.glob(f"{wdir}/*_s*")):
                r = load(v)
                if r is None:
                    print(f"  {Path(v).name:10s} (running)")
                    continue
                b = batches(r)
                ph = phases(w, st, b[0])
                line = f"  {Path(v).name:10s} all: {fmt(stats(*b))}"
                print(line)
                for p in np.unique(ph):
                    print(f"  {'':10s} phase {p}: {fmt(stats(*b, m=(ph == p)))}")


def data():
    for wdir in sorted(glob.glob(str(RES / "data_v5" / "*" / "*")) + glob.glob(str(RES / "data_v6" / "*" / "*"))):
        w, kind = Path(wdir).parent.name, Path(wdir).name
        print(f"== {Path(wdir).parent.parent.name} {w} {kind}")
        for v in sorted(glob.glob(f"{wdir}/*_s*")):
            r = load(v)
            if r is None:
                print(f"  {Path(v).name:12s} (running)")
                continue
            b = batches(r)
            ev = np.array([int(x.get("events", 0)) for x in r["log"]])
            first = int(np.flatnonzero(ev > 0)[0]) if (ev > 0).any() else len(ev)
            last = int(np.flatnonzero(ev > 0)[-1]) if (ev > 0).any() else len(ev)
            before = np.arange(len(ev)) < first
            during = (np.arange(len(ev)) >= first) & (np.arange(len(ev)) <= last + 20)
            after = np.arange(len(ev)) > last + 20
            print(f"  {Path(v).name:12s} all: {fmt(stats(*b))}")
            for lab, m in (("before", before), ("change+20", during), ("after", after)):
                if m.any():
                    print(f"  {'':12s} {lab:9s}: {fmt(stats(*b, m=m))}")
    for f in sorted(glob.glob(str(RES / "data_shell_new" / "*" / "*" / "*"))):
        r = load(f)
        if r is not None:
            print(f"  (data_shell_new) {f.split('results/')[1]}: {fmt(stats(*batches(r)))}")


def steady():
    for f in sorted(glob.glob(str(RES / "final_check_debt" / "*" / "*"))):
        w, b = Path(f).parent.name, Path(f).name
        r1, r0 = load(f), load(RES / "final_check" / w / b)
        print(f"== {w} {b}")
        for lab, r in (("no debt", r0), ("debt 60", r1)):
            print(f"  {lab:8s} " + (fmt(stats(*batches(r))) if r is not None else "(running)"))


if __name__ == "__main__":
    {"drift": drift, "data": data, "steady": steady}[sys.argv[1] if len(sys.argv) > 1 else "drift"]()
