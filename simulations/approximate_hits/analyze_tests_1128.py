#!/usr/bin/env python3
"""11-28 design tests, side by side with the runs they were derived from.

  auto   noise-scaled debt budget (results/auto_test/..., --debt-auto) vs the same run with the fixed budget of 60: hit %, recall of
         hits, debt stops, the measured budget(s), true damage (largest running total of 0.9 - retention over hits, reset at stops)
  ef2    a shorter serving search list (results/ef2_test/ef<E>/<w>/<b>/timed; ef512 = the current setting, rerun alongside): hit %,
         recall, serve time per hit, cache-path time, mean latency with misses charged DiskANN's measured time, speedup

  python3 simulations/approximate_hits/analyze_tests_1128.py auto [auto_var|auto_test] | ef2
"""
import sys
import json
import glob
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_debt as A          # noqa: E402

RES = Path("simulations/approximate_hits/results")


def run_stats(d):
    r = A.load(d)
    if r is None:
        return None
    b = A.batches(r)
    x = A.stats(*b)
    ev = r.get("events", [])
    return {"hit": 100 * x["hit"], "ret": x["ret"], "stops": sum(e.get("event") == "debt_stop" for e in ev),
            "B": [round(e["B"]) for e in ev if e.get("event") == "debt_budget"], "true": x["true_debt"]}


def fmt(s):
    if s is None:
        return "(running)".ljust(40)
    B = ("B " + "/".join(map(str, s["B"][:3])) + ("..." if len(s["B"]) > 3 else "")) if s["B"] else "B 60"
    return f"{s['hit']:5.1f}% {s['ret']:.3f} stops {s['stops']} dmg {s['true']:5.1f} {B}".ljust(46)


def auto(root="auto_var"):
    pairs = []
    for d in sorted(glob.glob(str(RES / root / "**" / "DONE"), recursive=True)) + \
             sorted(glob.glob(str(RES / root / "**" / "log.txt"), recursive=True)):
        d = Path(d).parent
        if d in [p[0] for p in pairs] or "k10probe" in str(d):
            continue
        rel = d.relative_to(RES / root)
        g = rel.parts[0]
        rest = Path(*rel.parts[1:])
        src = {"varyk": RES / "varyk_v7" / rest, "varyk_series": RES / "varyk_v7_series" / rest, "data": RES / "data_v7_noaudcand" / rest,
               "drift": RES / "drift_v7_noaudcand" / rest, "headline": RES / "final_v7_noaudcand" / rest}[g]
        pairs.append((d, src, f"{g}/{rest}"))
    print(f"{'run':58s} {'fixed budget 60':46s} {'noise-scaled budget':46s}")
    for d, src, name in sorted(pairs, key=lambda p: p[2]):
        print(f"{name:58s} {fmt(run_stats(src))} {fmt(run_stats(d))}")


def ef2():
    cells = sorted({tuple(Path(f).parts[-3:-1]) for f in glob.glob(str(RES / "ef2_test" / "ef*" / "*" / "b*" / "timed"))})
    print(f"{'cell':26s} {'ef2':>4s} {'hit %':>6s} {'recall':>7s} {'serve ms/hit':>12s} {'cache ms':>9s} {'mean ms':>8s} {'speedup':>8s}")
    for w, b in cells:
        for e in (64, 128, 256, 512):
            d = RES / "ef2_test" / f"ef{e}" / w / b / "timed"
            r = A.load(d)
            if r is None:
                continue
            t = r["timing"]
            hit = np.asarray(t["hit"], bool)
            dt = np.asarray(t["dt_ms"], float)
            back = float(np.mean(np.load(r["args"]["timing_compose"]))) * 1e3
            lat = dt + np.where(hit, 0.0, back)
            s = A.stats(*A.batches(r))
            sv = (t.get("stage_ms_hit") or {}).get("serve", float("nan"))
            print(f"{w + ' ' + b:26s} {e:4d} {100 * s['hit']:6.1f} {s['ret']:7.3f} {sv:12.2f} {dt.mean():9.2f} {lat.mean():8.2f} "
                  f"{back / lat.mean():7.2f}x")


if __name__ == "__main__":
    if sys.argv[1] == "auto":
        auto(*(sys.argv[2:3] or ["auto_var"]))
    else:
        ef2()
