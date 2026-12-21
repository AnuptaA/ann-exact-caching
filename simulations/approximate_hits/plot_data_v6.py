#!/usr/bin/env python3
"""Data-change figure, current design (11-27; results/latest/data.png): the shell burst (at query 42K, one batch inserts the vectors
ranked 11-100 of every warm-up query: 2.2M vectors on SPACEV, 1.6M on TriviaQA, ~11% of the database), cache 1%, age-aware credit,
every change known to the cache (data_v6, v6_jobs.py data). Columns: SPACEV Zipf 0.6, TriviaQA Zipf 0.6. Rows, per batch of 1,000
queries: hit rate; mean recall of hits; true damage (running total over hits of 0.9 - recall, from every hit's true recall, never
below 0, restarting at a stop; the debt technique's budget is 60); cache work (seconds of wall time: repopulation and calibration,
plus applying the updates in the burst batch; loaded machine).

  python3 simulations/approximate_hits/plot_data_v6.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("simulations/approximate_hits/results")
T = 0.9
CELLS = [("SPACEV, Zipf 0.6 (cache 1%): shell burst", "spacev-aker-0.6"), ("TriviaQA, Zipf 0.6 (cache 1%): shell burst", "triviaqa-ip-0.6")]
VARS = [("frozen_s0", "threshold frozen before the burst", "#999999", ":"), ("none_s0", "recalibration only", "#555555", "-"),
        ("debt_s0", "debt technique", "#D55E00", "-"), ("known_hold_s0", "known-change hold", "#0072B2", "-"),
        ("known_hold_debt_s0", "known-change hold + debt technique", "#CC79A7", "--")]


def series(f):
    r = json.loads(f.read_text())
    L = r["log"]
    t = np.array([b["t"] for b in L])
    s = np.array([b["served"] for b in L])
    rs = np.array([b["served_retention_sum"] for b in L])
    held = np.array([bool(b.get("held")) for b in L])
    hit = s / np.array([b["n"] for b in L])
    ret = np.where(s >= 20, rs / np.maximum(s, 1), np.nan)
    dmg, d_ = [], 0.0
    for i in range(len(t)):
        d_ = max(0.0, d_ + T * s[i] - rs[i])
        dmg.append(d_)
        if held[i]:
            d_ = 0.0
    work = {m["t"]: m["repop_s"] for m in r["cost"].get("maint", [])}
    for u in r["cost"].get("updates", []):
        work[u["t"]] = work.get(u["t"], 0.0) + u["s"]
    wk = np.array([work.get(int(x), np.nan) for x in t])
    ev = [b["t"] for b in L if b.get("events")]
    return t, hit, ret, np.array(dmg), wk, (ev[0] if ev else None)


def main():
    fig, ax = plt.subplots(4, len(CELLS), figsize=(7.2 * len(CELLS), 12), sharex="col", squeeze=False)
    for c, (title, w) in enumerate(CELLS):
        burst = None
        for v, lab, col, ls in VARS:
            f = RES / "data_v6" / w / "shell_burst" / v / "ogreedy.json"
            if not f.exists() or not (f.parent / "DONE").exists():
                continue
            t, hit, ret, dmg, wk, b0 = series(f)
            burst = burst or b0
            lw = 2.0 if v.startswith("debt") else 1.3
            ax[0, c].plot(t, 100 * hit, color=col, ls=ls, lw=lw, label=lab)
            ax[1, c].plot(t, ret, color=col, ls=ls, lw=lw)
            ax[2, c].plot(t, dmg, color=col, ls=ls, lw=lw)
            ax[3, c].plot(t, wk, color=col, ls=ls, lw=1.0)
        for k in range(4):
            if burst:
                ax[k, c].axvline(burst, color="k", ls=":", lw=0.9)
            ax[k, c].grid(alpha=0.25, lw=0.5)
        ax[1, c].axhline(T, color="red", ls=":", lw=0.8)
        ax[1, c].set_ylim(0.75, 1.0)
        ax[2, c].axhline(60, color="red", ls="--", lw=0.9, label="debt budget (60)")
        ax[2, c].legend(fontsize=7, loc="upper left")
        ax[3, c].set_yscale("log")
        ax[0, c].set_title(title, fontsize=10)
        ax[0, c].legend(fontsize=7.5)
        ax[3, c].set_xlabel("query")
    for k, lab in enumerate(["hit rate (%)", "mean recall of hits", "true damage (hits' worth of recall)",
                             "cache work per batch (s, loaded machine)"]):
        ax[k, 0].set_ylabel(lab)
    fig.suptitle("Data changes known to the cache: one batch inserts ~11% of the database at query 42K (age-aware credit)",
                 fontsize=10, y=0.995)
    fig.tight_layout()
    out = RES / "latest" / "data.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
