#!/usr/bin/env python3
"""Where the per-query latency goes (11-27), per timed cell: ours (age-aware credit, results/final_agesplit/<w>/b<b>/timed) vs the
baselines' timed runs (Aker / Proximity+: results/final_aker, QVCache: results/qvcache_det timed_*), all composed the same way:
latency of a query = its measured cache-path time + (if it is a miss) the backend's mean measured DiskANN time.

Columns (ms): hit %, decide = time to decide hit or miss (ours: stage-1 kNN over cached vectors + best-fit balls + intruders + model),
serve = extra time to produce a hit's answer (ours: the stage-2 search over cached vectors), backend = mean DiskANN time of a miss,
mean = mean latency per query. "saved per hit" = backend - (decide + serve): what one hit saves; "paid per miss" = decide.

  python3 simulations/approximate_hits/latency_breakdown.py [final|drift]
"""
import sys
import glob
import json
from pathlib import Path

import numpy as np

RES = Path("simulations/approximate_hits/results")


def composed(r, back_ms):
    t = r["timing"]
    hit = np.asarray(t["hit"], bool)
    dt = np.asarray(t["dt_ms"], float)
    lat = dt + np.where(hit, 0.0, back_ms)
    return hit, dt, lat


def ours_row(f):
    r = json.loads(Path(f).read_text())
    back = float(np.mean(np.load(r["args"]["timing_compose"]))) * 1e3
    hit, dt, lat = composed(r, back)
    sh, sm = r["timing"].get("stage_ms_hit", {}), r["timing"].get("stage_ms_miss", {})
    dec_h = sum(sh.get(k, 0.0) for k in ("knn", "balls", "shell", "model"))
    dec_m = sum(sm.get(k, 0.0) for k in ("knn", "balls", "shell", "model"))
    return {"hit": 100 * hit.mean(), "dec_hit": dec_h, "dec_miss": dec_m, "serve": sh.get("serve", 0.0), "dt_hit": dt[hit].mean(),
            "dt_miss": dt[~hit].mean(), "back": back, "mean": lat.mean(), "knn": sm.get("knn", 0), "balls": sm.get("balls", 0),
            "shell": sm.get("shell", 0)}


def base_row(f, back):
    r = json.loads(Path(f).read_text())
    hit, dt, lat = composed(r, back)
    return {"hit": 100 * hit.mean(), "dt_hit": dt[hit].mean() if hit.any() else 0.0, "dt_miss": dt[~hit].mean(), "mean": lat.mean()}


def final():
    print(f"{'cell':24s} | {'ours: hit%':>9s} {'decide':>6s} {'serve':>6s} {'(knn balls shell)':>18s} {'backend':>7s} {'mean':>6s} | "
          f"{'Aker hit/mean':>13s} {'Prox+ hit/mean':>14s} {'QVCache hit/mean':>16s} {'(QV miss path)':>14s} | none")
    for f in sorted(glob.glob(str(RES / "final_agesplit" / "*" / "b*" / "timed" / "ogreedy.json"))):
        w, b = Path(f).parts[-4], Path(f).parts[-3]
        if not (Path(f).parent / "DONE").exists():
            continue
        o = ours_row(f)
        cols = []
        for mode in ("aker", "prox"):
            g = RES / "final_aker" / w / b / f"{mode}_timed" / "aker.json"
            cols.append(base_row(g, o["back"]) if g.exists() else None)
        qv = [x for x in sorted(glob.glob(str(RES / "qvcache_det" / w / b / "runs" / "timed_*.json"))) if not x.endswith(".perq.json")]
        q = base_row(qv[0], o["back"]) if qv else None
        fmt = lambda x: "-" if x is None else f"{x['hit']:4.1f}/{x['mean']:6.2f}"
        qmiss = "-" if q is None else f"{q['dt_miss']:.2f}"
        print(f"{w + ' ' + b[1:]:24s} | {o['hit']:9.1f} {o['dec_miss']:6.2f} {o['serve']:6.2f} "
              f"({o['knn']:5.2f} {o['balls']:5.2f} {o['shell']:5.2f}) {o['back']:7.2f} {o['mean']:6.2f} | "
              f"{fmt(cols[0]):>13s} {fmt(cols[1]):>14s} {fmt(q):>16s} {qmiss:>14s} | {o['back']:.2f}")


def drift():
    for d in sorted(glob.glob(str(RES / "drift_v6_timed" / "*" / "*"))):
        w, st = Path(d).parts[-2], Path(d).parts[-1]
        for v in ("none_s0", "debt_s0"):
            f = Path(d) / v / "ogreedy.json"
            if f.exists():
                o = ours_row(f)
                print(f"{w:18s} {st:10s} ours {v:8s} hit {o['hit']:5.1f}%  decide {o['dec_miss']:5.2f}  serve {o['serve']:5.2f}  "
                      f"backend {o['back']:6.2f}  mean {o['mean']:6.2f} ms")
        for mode in ("aker", "prox"):
            g = RES / "drift_base" / w / st / f"{mode}_timed" / "aker.json"
            if g.exists():
                x = base_row(g, o["back"])
                print(f"{'':29s} {mode:13s} hit {x['hit']:5.1f}%  path hit {x['dt_hit']:.3f} miss {x['dt_miss']:.3f}  mean {x['mean']:6.2f} ms")


if __name__ == "__main__":
    {"final": final, "drift": drift}[sys.argv[1] if len(sys.argv) > 1 else "final"]()
