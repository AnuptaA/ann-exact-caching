#!/usr/bin/env python3
"""Composed-latency figure for pgvector (11-29; results/latest/pg_speedup.png): speedup in mean single-client latency over pgvector alone
(pg_compose.py's numbers) against the cache size, one row per deployment (aker: 16 GB container, 128 kB shared buffers; pg25: same
container, 4 GB; host: no memory limit, index and table in memory), one column per workload. Hollow: recall of hits below 0.89.
The disk-bound cells (TriviaQA / LAION / MedRAG in the 16 GB container) have seconds-long searches, so a cache's speedup there is about
1 / (1 - hit rate).

  .venv-ann/bin/python simulations/approximate_hits/pgvector/plot_pg_compose.py [--ours-root pg_v8]
"""
import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pg_compose as C

RES = Path("simulations/approximate_hits/results")
TITLES = {"spacev-aker-0.99": "SPACEV, Zipf 0.99", "spacev-aker-0.6": "SPACEV, Zipf 0.6", "triviaqa-ip-0.99": "TriviaQA, Zipf 0.99",
          "triviaqa-ip-0.6": "TriviaQA, Zipf 0.6", "rc-diffusiondb": "LAION-Prompts", "medrag-ip-100k": "MedRAG-Zipf 100K"}
STYLE = {"ours": ("Ours (v8 default)", "#D55E00", "o", 2.4), "Aker": ("Aker, tuned", "#0072B2", "D", 1.5),
         "Proximity+": ("Proximity+, tuned", "#56B4E9", "v", 1.5), "QVCache": ("QVCache (official), tuned", "#009E73", "s", 1.5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours-root", default="pg_v8")
    ap.add_argument("--deps", default="aker,pg25,host", help="12-02: deployments (rows) to draw, e.g. aker,host for the paper")
    a = ap.parse_args()
    deps = [d for d in C.DEPS if d[0] in a.deps.split(",")]
    fig, axes = plt.subplots(len(deps), len(C.WS), figsize=(3.3 * len(C.WS), 2.9 * len(deps)), squeeze=False)
    runs = {}
    for r, (dep, root, desc) in enumerate(deps):
        for c, w in enumerate(C.WS):
            ax = axes[r, c]
            f = RES / root / w / "backend_s50.json"
            if not f.exists():
                ax.text(0.5, 0.5, "not measured", ha="center", va="center", transform=ax.transAxes)
                continue
            L = json.loads(f.read_text())["limit10"]["mean_ms"]
            bs = C.BUDGETS.get(w, C.DEFAULT_B)
            for t, (lab, col, mk, lw) in STYLE.items():
                pts = []
                for i, b in enumerate(bs):
                    if (w, b) not in runs:
                        runs[(w, b)] = C.runs(w, b, a.ours_root)
                    R = runs[(w, b)]
                    if t not in R:
                        continue
                    hit, dt, rec = R[t]
                    sp = L / float(np.mean(dt + np.where(hit, 0.0, L)))
                    pts.append((i, sp, rec))
                if not pts:
                    continue
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=lw, alpha=0.9)
                for i, sp, rec in pts:
                    ax.plot(i, sp, marker=mk, ms=6, color=col, mfc=col if rec >= 0.89 else "white", mew=1.4)
            ax.axhline(1.0, color="gray", ls="--", lw=1)
            ax.set_xticks(range(len(bs)))
            ax.set_xticklabels([f"{100 * float(b):g}%" for b in bs], fontsize=8)
            ax.grid(alpha=0.25, lw=0.5)
            ax.set_title(f"{TITLES[w]}  ({L:,.0f} ms)" if L >= 100 else f"{TITLES[w]}  ({L:.1f} ms)", fontsize=9)
            if c == 0:
                ax.set_ylabel({"aker": "16 GB container", "pg25": "16 GB, 4 GB buffers", "host": "data in memory"}[dep] + ": speedup",
                              fontsize=9)
    h = [plt.Line2D([], [], color=c_, marker=m, lw=lw, ms=6) for (_, c_, m, lw) in STYLE.values()]
    h.append(plt.Line2D([], [], color="k", marker="o", mfc="white", lw=0, ms=6))
    fig.legend(h, [v[0] for v in STYLE.values()] + ["hollow: recall of hits below 0.89"], loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle("Caches in front of pgvector: mean-latency speedup over pgvector alone (cache path measured; a miss costs pgvector's "
                 "measured mean in that deployment, in brackets)\nrows: aker = 16 GB container, 128 kB shared buffers; pg25 = same, 4 GB; "
                 "host = no memory limit, data in memory", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    out = RES / "latest" / "pg_speedup.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
