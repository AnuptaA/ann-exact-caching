#!/usr/bin/env python3
"""Headline sweep table (11-27, diag_pop_jobs.py 3): hit rate % / mean retention of hits per cell for the population variants with the
current core (final_split = the current default, final_credfull = full credit, final_agesplit = age-aware split credit), seeds 0 / 1,
next to results/final (old core: raw intruder count) and the tuned baselines (QVCache, Aker, Proximity+, best at retention >= 0.89).
A run's last-quarter hit rate is shown too (a collapse shows as a last quarter far below the whole run).

  python3 simulations/approximate_hits/sweep_table.py
"""
import json
import glob
from pathlib import Path

import numpy as np

RES = Path("simulations/approximate_hits/results")
VARS = [("final", "old core"), ("final_split", "split"), ("final_credfull", "full"), ("final_agesplit", "age+split"),
        ("final_agesplit_debt", "age+split+debt")]


def stats(f):
    f = Path(f)
    if not f.exists() or not (f.parent / "DONE").exists():
        return None
    L = json.loads(f.read_text())["log"]
    n = sum(b["n"] for b in L)
    s = sum(b["served"] for b in L)
    q = L[3 * len(L) // 4:]
    return 100 * s / n, sum(b["served_retention_sum"] for b in L) / max(s, 1), 100 * sum(b["served"] for b in q) / sum(b["n"] for b in q)


def base_best(w, b):
    out = {}
    d = RES / "aker_v2" / w / f"trace_b{b}"
    for mode in ("prox", "init"):
        best = None
        for f in d.glob(f"{mode}*.json"):
            try:
                s = json.loads(f.read_text())["summary"]
            except Exception:
                continue
            if s["retention_vs_backend"] >= 0.89 and (best is None or s["hit_rate"] > best):
                best = s["hit_rate"]
        out[mode] = None if best is None else 100 * best
    f = RES / "qvcache_det" / w / f"b{b}" / "final.json"
    out["qv"] = 100 * json.loads(f.read_text())["hit_mean"] if f.exists() else None
    return out


def main():
    cells = sorted({(Path(f).parts[-4], Path(f).parts[-3]) for f in glob.glob(str(RES / "final" / "*" / "b*" / "headline" / "ogreedy.json"))
                    if Path(f).parts[-4] != "medrag-ip"}, key=lambda c: (c[0], float(c[1][1:])))
    hdr = f"{'cell':26s} " + " ".join(f"{lab:>22s}" for _, lab in VARS) + f" {'QVCache':>8s} {'Aker':>6s} {'Prox+':>6s}"
    print(hdr)
    print(" " * 27 + " ".join(f"{'s0 / s1 (last quarter)':>22s}" for _ in VARS))
    for w, b in cells:
        row = f"{w + ' ' + b[1:]:26s} "
        for v, _ in VARS:
            sub = ("headline", "headline_s1") if v == "final" else ("headline_s0", "headline_s1")
            r = [stats(RES / v / w / b / s / "ogreedy.json") for s in sub]
            txt = " / ".join("  -  " if x is None else f"{x[0]:4.1f}({x[2]:4.1f})" + ("*" if x[1] < 0.89 else "") for x in r)
            row += f"{txt:>22s} "
        bb = base_best(w, b[1:])
        row += " ".join(f"{'-' if bb[k] is None else f'{bb[k]:.1f}':>6s}" for k in ("qv", "init", "prox"))
        print(row)
    print("hit rate % over the whole run (last quarter in parentheses); * = retention below 0.89; baselines: best at retention >= 0.89")


if __name__ == "__main__":
    main()
