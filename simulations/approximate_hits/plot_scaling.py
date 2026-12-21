#!/usr/bin/env python3
"""Dataset-scaling figure (11-29; results/latest/scaling.png): hit rate at the promised recall T = 0.9 against the number of vectors
(SPACEV prefixes: 1M, 3M, 10M, and the SPACEV1B prefixes 30M, 100M), cache 1% and 10% of the dataset, Zipf 0.99 and 0.6, exact
backend, k = 10.
  Ours        mean of seeds 0 and 1: <SCALE_ROOT, default scale_v8>/<w>-n<N>/b<b>/headline_s{0,1} (10M: <FINAL_ROOT, final_v8>)
  Aker, Proximity+   best hit rate among their tuned runs with mean recall >= T - 0.01 (aker_v2/<w>-n<N>/trace_b<b>; 10M: aker_v2/<w>)
  QVCache     qvcache_det/<w>-n<N>/b<b>/final.json where it exists (10M: qvcache_det/<w>)
Hollow: no setting reaches T - 0.01.

  python3 simulations/approximate_hits/plot_scaling.py      (.venv-ann)
"""
import os
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_varyk as V

RES = Path("simulations/approximate_hits/results")
NS = (1_000_000, 3_000_000, 10_000_000, 30_000_000, 100_000_000)
PANELS = [("SPACEV Zipf 0.99, cache 1%", "spacev-aker-0.99", "0.01"), ("SPACEV Zipf 0.99, cache 10%", "spacev-aker-0.99", "0.1"),
          ("SPACEV Zipf 0.6, cache 1%", "spacev-aker-0.6", "0.01"), ("SPACEV Zipf 0.6, cache 10%", "spacev-aker-0.6", "0.1")]
SCALE_ROOT = os.environ.get("SCALE_ROOT", "scale_v8")
FINAL_ROOT = os.environ.get("SCALE_FINAL_ROOT", "final_v8")
T, TOL = 0.9, 0.01
STYLE = {"ours": (f"Ours ({'v7' if 'v7' in SCALE_ROOT else 'v8'} default; 2 seeds)", "#D55E00", "o", 2.4), "aker": ("Aker (adaptive thresholds), tuned", "#0072B2", "D", 1.5),
         "prox": ("Proximity+, tuned", "#56B4E9", "v", 1.5), "qvcache": ("QVCache (official), tuned", "#009E73", "s", 1.5)}


def prep(w, n):
    return w if n == 10_000_000 else f"{w}-n{n}"


def point(tech, w, b, n):
    p = prep(w, n)
    if tech == "ours":
        d = RES / (FINAL_ROOT if n == 10_000_000 else SCALE_ROOT) / p / f"b{b}"
        v = [x for x in (V.TS_.sim(d / f"headline_s{s}" / "ogreedy.json") for s in (0, 1)) if x]
        return (float(np.mean([x[0] for x in v])), min(x[1] for x in v)) if v else None
    if tech in ("aker", "prox"):
        cs = []
        for f in (RES / "aker_v2" / p / f"trace_b{b}").glob("*.json"):
            st = f.stem
            if (st.startswith("prox")) != (tech == "prox") or not (st.startswith("prox") or st.startswith("init_at")):
                continue
            try:
                s = json.loads(f.read_text())["summary"]
            except Exception:
                continue
            cs.append((100 * s["hit_rate"], s["retention_vs_backend"]))
        if not cs:
            return None
        ok = [c for c in cs if c[1] >= T - TOL]
        return max(ok) if ok else max(cs, key=lambda c: c[1])
    f = RES / "qvcache_det" / p / f"b{b}" / "final.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return 100 * float(np.mean(d["hit_rate"])), float(np.mean(d["retention"]))


def main():
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), squeeze=False)
    rows = []
    for i, (title, w, b) in enumerate(PANELS):
        ax = axes[0, i]
        for tech, (lab, col, mk, lw) in STYLE.items():
            pts = [(n, point(tech, w, b, n)) for n in NS]
            pts = [(n, p) for n, p in pts if p]
            if not pts:
                continue
            ax.plot([n for n, _ in pts], [p[0] for _, p in pts], color=col, lw=lw, alpha=0.9)
            for n, p in pts:
                ok = p[1] >= T - TOL
                ax.plot(n, p[0], marker=mk, ms=8, color=col, mfc=col if ok else "white", mew=1.6)
                rows.append(f"| {title} | {n // 1_000_000}M | {lab.split(' (')[0].split(',')[0]} | {p[0]:.1f} | {p[1]:.3f} |")
        ax.set_xscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels([f"{n // 1_000_000}M" for n in NS])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.set_xlabel("vectors in the database")
        if i == 0:
            ax.set_ylabel("hit rate (%)")
    h = [plt.Line2D([], [], color=c, marker=m, lw=lw, ms=7) for (_, c, m, lw) in STYLE.values()]
    h.append(plt.Line2D([], [], color="k", marker="o", mfc="white", lw=0, ms=7))
    fig.legend(h, [v[0] for v in STYLE.values()] + ["hollow: recall below T - 0.01"], loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle("Hit rate at promised recall 0.9 as the database grows (SPACEV prefixes; cache = a fixed share of the vectors)", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    out = RES / "latest" / "scaling.png"
    fig.savefig(out, dpi=120)
    (RES / "latest" / "scaling_table.md").write_text("| panel | vectors | technique | hit % | recall of hits |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
