#!/usr/bin/env python3
"""LRU-vs-ours diagnosis (11-26): per post-warm-up request, which runs served it, cross-tabulated by the request's reuse class
from reuse.py (number of earlier requests whose top-20 holds >= 9 of its top-10: 0, 1, >= 2; exact repeat or not).

  python3 simulations/approximate_hits/diag_lru/crosstab.py WORKLOAD BUDGET RUN ...   (runs under results/lru_dive/<w>/b<b>/)
"""
import sys
import json
from pathlib import Path
import numpy as np

RES = Path("simulations/approximate_hits/results")


def served(path, N):
    r = json.loads(Path(path).read_text())
    f = np.zeros(N, bool)
    f[np.asarray(r["served_pos"], dtype=np.int64)] = True
    log = r["log"]
    return f, r["args"]["warmup"], sum(b["served"] for b in log) / sum(b["n"] for b in log), r


def main():
    w, b, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
    z = np.load(RES / "lru_dive" / w / "reuse_thr9.npz")
    nprev, last, exact = z["nprev"], z["last"], z["exact_prev"]
    N = len(nprev)
    S = {}
    for name in runs:
        f, W, hr, r = served(RES / "lru_dive" / w / f"b{b}" / name / ("ogreedy.json" if "lru" not in name else "lru.json"), N)
        S[name] = f
        print(f"{name:16s} logged hit rate {100 * hr:.1f}%  served after warm-up {100 * f[W:].mean():.1f}%")
    m = np.arange(N) >= W
    gap = np.where(last >= 0, np.arange(N) - last, -1)
    classes = [("no earlier coverer", nprev == 0), ("exactly 1 earlier coverer", nprev == 1), (">= 2 earlier coverers", nprev >= 2),
               ("  1 coverer, exact repeat", (nprev == 1) & exact), ("  1 coverer, not exact", (nprev == 1) & ~exact),
               ("  1 coverer, gap <= 1000", (nprev == 1) & (gap <= 1000) & (gap > 0)),
               ("  1 coverer, gap 1000-20000", (nprev == 1) & (gap > 1000) & (gap <= 20000)),
               ("  1 coverer, gap > 20000", (nprev == 1) & (gap > 20000))]
    hdr = f"{'class':30s} {'share':>6s} " + " ".join(f"{n[:14]:>14s}" for n in runs)
    print(hdr)
    for name, c in classes:
        c = c & m
        print(f"{name:30s} {100 * c.mean() / m.mean():5.1f}% " + " ".join(f"{100 * S[n][c].mean():13.1f}%" for n in runs))
    if len(runs) >= 2:
        a, l = runs[0], [n for n in runs if "lru" in n][0]
        only_l = S[l] & ~S[a] & m
        only_a = S[a] & ~S[l] & m
        print(f"\nserved by {l} not {a}: {100 * only_l.sum() / m.sum():.1f}% of requests; by {a} not {l}: {100 * only_a.sum() / m.sum():.1f}%")
        for name, c in classes[:3]:
            print(f"  of the {l}-only hits, {name}: {100 * (only_l & c).sum() / max(only_l.sum(), 1):.1f}%;"
                  f"  of the {a}-only hits: {100 * (only_a & c).sum() / max(only_a.sum(), 1):.1f}%")
        lst = (only_l & (nprev == 1))
        print(f"  {l}-only hits with 1 coverer: median gap to the coverer {np.median(gap[lst]) if lst.any() else -1:.0f} requests")


if __name__ == "__main__":
    main()
