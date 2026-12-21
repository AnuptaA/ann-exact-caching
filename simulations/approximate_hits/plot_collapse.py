#!/usr/bin/env python3
"""The population collapse (11-27) in one figure (results/latest/population_collapse.png): per cell, hit rate (per 5 batches of 1,000
queries) and number of cache entries over a stationary stream, for the eviction-credit variants:
  split credit (the current default), full credit, age-aware split credit, and the warm-up cache never changed (frozen).
Rows: hit rate, entries, entries evicted per batch (where logged with --og-diag).

  python3 simulations/approximate_hits/plot_collapse.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("simulations/approximate_hits/results")
D = RES / "diag_pop"
CELLS = [
    ("MedRAG 100K, cache 0.01%", [("split credit (default)", D / "medrag-ip-100k/b0.0001/base_diag_s0", "#7F7F7F", "-"),
                                  ("full credit", D / "medrag-ip-100k/b0.0001/credfull_diag_s0", "#0072B2", "-"),
                                  ("age-aware split credit", D / "medrag-ip-100k/b0.0001/age_diag_s0", "#D55E00", "-"),
                                  ("warm-up cache frozen", D / "medrag-ip-100k/b0.0001/freeze_s0", "black", ":")]),
    ("TriviaQA Zipf 0.6, cache 3%", [("split credit, old core (results/final)", RES / "final/triviaqa-ip-0.6/b0.03/headline", "#BBBBBB", "--"),
                                     ("split credit (default)", RES / "final_split/triviaqa-ip-0.6/b0.03/headline_s0", "#7F7F7F", "-"),
                                     ("full credit", RES / "final_credfull/triviaqa-ip-0.6/b0.03/headline_s0", "#0072B2", "-"),
                                     ("age-aware split credit", RES / "final_agesplit/triviaqa-ip-0.6/b0.03/headline_s0", "#D55E00", "-")]),
    ("LAION-Prompts, cache 0.3%", [("split credit, old core (results/final)", RES / "final/rc-diffusiondb/b0.003/headline", "#BBBBBB", "--"),
                                   ("split credit (default)", RES / "final_split/rc-diffusiondb/b0.003/headline_s0", "#7F7F7F", "-"),
                                   ("full credit", RES / "final_credfull/rc-diffusiondb/b0.003/headline_s0", "#0072B2", "-"),
                                   ("age-aware split credit", RES / "final_agesplit/rc-diffusiondb/b0.003/headline_s0", "#D55E00", "-"),
                                   ("warm-up cache frozen", D / "rc-diffusiondb/b0.003/freeze_s0", "black", ":")]),
]


def series(d):
    f = Path(d) / "ogreedy.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    L = r["log"]
    t = np.array([b["t"] for b in L])
    hit = np.array([b["served"] / b["n"] for b in L])
    ent = np.array([b["entries"] for b in L])
    k = 5
    m = len(hit) // k * k
    th, hh = t[k - 1:m:k], hit[:m].reshape(-1, k).mean(1)
    ev = None
    G = r.get("og_log", [])
    if G and "diag" in G[0]:
        ev = (np.array([g["t"] for g in G]), np.array([g["diag"]["victims"]["n"] for g in G]))
    return th, hh, t, ent, ev


def main():
    fig, ax = plt.subplots(3, len(CELLS), figsize=(5.8 * len(CELLS), 10), sharex="col", squeeze=False)
    for c, (title, runs) in enumerate(CELLS):
        for lab, d, col, ls in runs:
            s = series(d)
            if s is None:
                continue
            th, hh, t, ent, ev = s
            ax[0, c].plot(th, 100 * hh, color=col, ls=ls, lw=1.6, label=lab)
            ax[1, c].plot(t, ent, color=col, ls=ls, lw=1.4)
            if ev is not None:
                ax[2, c].plot(ev[0], ev[1], color=col, ls=ls, lw=1.2)
        if not ax[2, c].lines:
            ax[2, c].text(0.5, 0.5, "not logged (only the instrumented MedRAG runs)", transform=ax[2, c].transAxes, ha="center")
        ax[0, c].set_title(title)
        ax[0, c].legend(fontsize=7.5)
        ax[2, c].set_xlabel("query")
        for k in range(3):
            ax[k, c].grid(alpha=0.25, lw=0.5)
    ax[0, 0].set_ylabel("hit rate (%), per 5,000 queries")
    ax[1, 0].set_ylabel("entries in the cache")
    ax[2, 0].set_ylabel("entries evicted per batch")
    fig.suptitle("Population collapse on stationary streams: the eviction credit of entries added recently covers only their few batches "
                 "in the cache (age bias); split credit amplifies it", fontsize=10, y=0.995)
    fig.tight_layout()
    out = RES / "latest" / "population_collapse.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
