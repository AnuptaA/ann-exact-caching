#!/usr/bin/env python3
"""Hit-rate screening table for candidate workloads (doc 9av): per cache size, ours (final config) and the best LRU /
QVCache / real-Aker setting whose mean hit retention reaches T - 0.01 (plot_headline's rule; hollow = none does,
then the highest-retention setting), plus the screening statistics.

  python3 simulations/approximate_hits/realcand_summary.py rc-diffusiondb rc-wildchat ...
"""
import sys
import json
from pathlib import Path

RES = Path("simulations/approximate_hits/results")
T, TOL = 0.9, 0.01
BUDGETS = [0.003, 0.01, 0.03, 0.1]


def sim(path):
    if not path.exists():
        return None
    log = json.loads(path.read_text())["log"]
    n, s = sum(b["n"] for b in log), sum(b["served"] for b in log)
    return (100.0 * s / n, sum(b["served_retention_sum"] for b in log) / s) if n and s else (0.0, 1.0)


def aker(path):
    try:
        s = json.loads(path.read_text())["summary"]
        return 100 * s["hit_rate"], s["retention_vs_backend"]
    except Exception:
        return None


def best(c):
    c = [(n, r) for n, r in c if r]
    if not c:
        return None
    ok = [x for x in c if x[1][1] >= T - TOL]
    n, r = max(ok, key=lambda x: x[1][0]) if ok else max(c, key=lambda x: x[1][1])
    return n, r[0], r[1], bool(ok)


def fmt(x):
    return "      —      " if x is None else f"{x[1]:5.1f} ({x[2]:.2f}){'' if x[3] else '*'}"


def main():
    for prep in sys.argv[1:]:
        sc = RES / "online" / prep / "screen.json"
        if sc.exists():
            s = json.loads(sc.read_text())
            print(f"\n{prep}: exact {100*s['exact_repeat_share']:.1f}%  near9 {100*s['near9_share']:.1f}%  "
                  f"near8 {100*s['near8_share']:.1f}%  near5 {100*s['near5_share']:.1f}%  d10 CV {s['d10_cv']:.3f}  "
                  f"d1/d10 {s['d1_over_d10_median']:.3f}")
        print(f"{'size':>6} | {'ours':^13} | {'LRU':^13} | {'QVCache':^13} | {'Aker':^13} | ours / best alt")
        for b in BUDGETS:
            d = RES / "realcand" / prep / f"b{b:g}"
            o = sim(d / "ogreedy.json")
            ours = ("ours", o[0], o[1], o[1] >= T - TOL) if o else None
            lru = best([(f.stem, sim(f)) for f in sorted(d.glob("lru_*.json"))])
            qv = best([(f.stem, sim(f)) for f in sorted(d.glob("qvcache_*.json"))])
            ak = best([(f.stem, aker(f)) for f in sorted((RES / "aker_real" / prep / f"trace_b{b:g}").glob("*.json"))])
            alts = [x for x in (lru, qv, ak) if x and x[3]]
            ratio = f"{ours[1] / max(x[1] for x in alts):.2f}x" if ours and alts and max(x[1] for x in alts) > 0 else "—"
            print(f"{100*b:5.1f}% | {fmt(ours)} | {fmt(lru)} | {fmt(qv)} | {fmt(ak)} | {ratio}")
    print("\nhit rate % (mean hit retention); * = no setting reaches the target")


if __name__ == "__main__":
    main()
