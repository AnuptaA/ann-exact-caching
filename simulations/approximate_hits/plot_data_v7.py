#!/usr/bin/env python3
"""Data-change figure for the v7 default (11-27; results/latest/data.png). The shell change: 11% of the database (vectors ranked 11-100
of the warm-up queries) is inserted and as many vectors are deleted, either at once at request 40,000 (burst) or spread over the
stream (gradual). Cache 1% of SPACEV / TriviaQA Zipf 0.6, exact backend, every change known to the cache.

Columns: SPACEV burst, TriviaQA burst, SPACEV gradual, TriviaQA gradual. Rows, per batch of 1,000 queries: hit rate; mean recall of
hits; true damage (running total over hits of 0.9 - recall, from every hit's true recall, never below 0; ours restarts it at a stop,
the baselines never stop). Lines: ours (v7 default: known-change hold + debt technique), ours with recalibration only, ours with the
threshold frozen before the changes; Aker (tuned, Delta 0), Aker with its update reserve (Delta 10), Proximity+ (tuned).
The cost of applying the changes is a separate figure (plot_update_cost.py).

  python3 simulations/approximate_hits/plot_data_v7.py [--ours-root data_v7_noaudcand] [--out FILE]
"""
import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("simulations/approximate_hits/results")
T = 0.9
COLS = [("SPACEV, Zipf 0.6: burst", "spacev-aker-0.6", "burst"), ("TriviaQA, Zipf 0.6: burst", "triviaqa-ip-0.6", "burst"),
        ("SPACEV, Zipf 0.6: gradual", "spacev-aker-0.6", "gradual"), ("TriviaQA, Zipf 0.6: gradual", "triviaqa-ip-0.6", "gradual")]
# (source, file stem, label, color, line style, width)
LINES = [("ours", "known_hold_debt_s0", "ours (known-change hold + debt technique)", "#D55E00", "-", 2.2),
         ("ours", "debt_s0", "ours, debt technique only (no hold)", "#E69F00", "--", 1.6),
         ("ours", "none_s0", "ours, recalibration only", "#555555", "-", 1.1),
         ("ours", "frozen_s0", "ours, threshold frozen before the changes", "#999999", ":", 1.2),
         ("base", "aker", "Aker (tuned)", "#0072B2", "-", 1.3),
         ("base", "aker_d10", "Aker with its update reserve (Delta 10)", "#0072B2", "--", 1.1),
         ("base", "prox", "Proximity+ (tuned)", "#56B4E9", "-", 1.3)]
# 11-29 --v8: the v8 default (debt technique with the noise-scaled budget, no known-change hold; data_v8, seed 0). The references
# without the debt technique (recalibration only; threshold frozen) are the same configuration under v7 and v8 (the budget only acts
# through the debt technique), so they come from the v7 runs.
import os as _os
V8_ROOT = _os.environ.get("DATA_V8_ROOT", "data_v8")      # 12-02: DATA_V8_ROOT=data_v9 -> the v9 runs (v8 + automatic serving search list)
LINES_V8 = [(V8_ROOT, "debt_s0", "ours (debt technique, noise-scaled budget)", "#D55E00", "-", 2.2),
            ("data_v7_noaudcand", "none_s0", "ours, recalibration only", "#555555", "-", 1.1),
            ("data_v7_noaudcand", "frozen_s0", "ours, threshold frozen before the changes", "#999999", ":", 1.2),
            ("base", "aker", "Aker (tuned)", "#0072B2", "-", 1.3),
            ("base", "aker_d10", "Aker with its update reserve (Delta 10)", "#0072B2", "--", 1.1),
            ("base", "prox", "Proximity+ (tuned)", "#56B4E9", "-", 1.3)]


def budget_steps(r, t_end):
    """(t, B) steps of a run's noise-scaled debt budget ("debt_budget" events), or None"""
    ev = [e for e in r.get("events", []) if e.get("event") == "debt_budget"]
    if not ev:
        return None
    t = [e["t"] for e in ev] + [t_end]
    return np.array(t), np.array([e["B"] for e in ev] + [ev[-1]["B"]])


def series(log, held_key=True):
    t = np.array([b["t"] for b in log])
    s = np.array([b["served"] for b in log], dtype=float)
    rs = np.array([b["served_retention_sum"] for b in log])
    n = np.array([b["n"] for b in log], dtype=float)
    held = np.array([bool(b.get("held")) for b in log])
    ret = np.where(s >= 20, rs / np.maximum(s, 1), np.nan)
    dmg, d_ = [], 0.0
    for i in range(len(t)):
        d_ = max(0.0, d_ + T * s[i] - rs[i])
        dmg.append(d_)
        if held[i]:
            d_ = 0.0
    ev = [b["t"] for b in log if b.get("events")]
    return t, 100 * s / n, ret, np.array(dmg), (ev[0] if ev else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours-root", default="data_v7_noaudcand")
    ap.add_argument("--out", default=str(RES / "latest" / "data.png"))
    ap.add_argument("--v8", action="store_true", help="11-29: the v8 default's lines (LINES_V8)")
    a = ap.parse_args()
    fig, ax = plt.subplots(3, len(COLS), figsize=(5.0 * len(COLS), 9.6), sharex="col", squeeze=False)
    for c, (title, w, sched) in enumerate(COLS):
        first_ev = None
        steps = None
        for src, stem, lab, col, ls, lw in (LINES_V8 if a.v8 else LINES):
            if src != "base":
                f = RES / (a.ours_root if src == "ours" else src) / w / f"shell_{sched}" / stem / "ogreedy.json"
                if not (f.parent / "DONE").exists():
                    continue
            else:
                f = RES / "data_base" / w / f"shell_{sched}" / f"{stem}.json"
                if not f.exists():
                    continue
            r = json.loads(f.read_text())
            t, hit, ret, dmg, ev = series(r["log"])
            first_ev = first_ev or ev
            if a.v8 and src == V8_ROOT:
                steps = budget_steps(r, t[-1])
            ax[0, c].plot(t, hit, color=col, ls=ls, lw=lw, label=lab)
            ax[1, c].plot(t, ret, color=col, ls=ls, lw=lw)
            ax[2, c].plot(t, dmg, color=col, ls=ls, lw=lw)
        for k in range(3):
            if sched == "burst" and first_ev:
                ax[k, c].axvline(first_ev, color="k", ls=":", lw=0.9)
            ax[k, c].grid(alpha=0.25, lw=0.5)
        ax[1, c].axhline(T, color="red", ls=":", lw=0.8)
        ax[1, c].set_ylim(0.7, 1.0)
        if a.v8 and steps is not None:
            ax[2, c].step(steps[0], steps[1], where="post", color="red", ls="--", lw=0.9,
                          label=f"ours' debt budget ({', '.join(f'{x:.0f}' for x in steps[1][:-1])})")
        elif not a.v8:
            ax[2, c].axhline(60, color="red", ls="--", lw=0.9, label="debt budget (60)")
        ax[0, c].set_title(title, fontsize=10)
        ax[2, c].set_xlabel("query")
    ax[0, 0].legend(fontsize=7.5, loc="upper right")
    for c in range(len(COLS)) if a.v8 else (0,):
        ax[2, c].legend(fontsize=7.5, loc="upper left")
    for k, lab in enumerate(["hit rate (%)", "mean recall of hits", "true damage (hits' worth of recall)"]):
        ax[k, 0].set_ylabel(lab)
    fig.suptitle("Informed data changes: 11% of the database inserted and as many vectors deleted, at once at query 40K (burst) "
                 "or over the stream (gradual); cache 1%", fontsize=10, y=0.995)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
