#!/usr/bin/env python3
"""Vary-k figure (11-29; results/latest/varyk.png): hit rate at the promised recall T = 0.9 against k (1, 5, 10, 100) on three cells
(SPACEV Zipf 0.99 1%, TriviaQA Zipf 0.6 1%, MedRAG 100K 0.1%), exact backend.
  Ours        the v8 default, mean of seeds 0 and 1 (recall strip: the lower seed): varyk_v8/k<k>/<w>/b<b>/headline_s{0,1}
              (k = 10: final_v8/<w>/b<b>/headline_s{0,1}); its ball menu scales with k (the 1-2-5 series, --ball-k-series)
  Aker, Proximity+   the best hit rate among their tuned runs at that k (aker_v2_k<k>/<w>/trace_b<b>; k = 10: aker_v2) whose mean
              recall over hits is >= T - 0.01
  QVCache     its full-stream confirmation at that k (qvcache_det_k<k>/<w>/b<b>/final.json; k = 10: qvcache_det)
Hollow: no setting reaches T - 0.01 (the highest-recall setting is drawn). Strip: recall of hits minus T.

  python3 simulations/approximate_hits/plot_varyk.py      (.venv-ann)
"""
import os
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec

import plot_tsweep as TS_

RES = Path("simulations/approximate_hits/results")
CELLS = [("SPACEV, Zipf 0.99, 1%", "spacev-aker-0.99", "0.01"), ("TriviaQA, Zipf 0.6, 1%", "triviaqa-ip-0.6", "0.01"),
         ("MedRAG-Zipf 100K, 0.1%", "medrag-ip-100k", "0.001")]
KS = (1, 5, 10, 100)
T = 0.9
TOL = 0.01
OURS_ROOT = os.environ.get("VARYK_OURS_ROOT", "varyk_v8")
FINAL_ROOT = os.environ.get("VARYK_FINAL_ROOT", "final_v8")
STYLE = {"ours": ("Ours (v8 default; 2 seeds)", "#D55E00", "o", 2.4), "aker": ("Aker (adaptive thresholds), tuned at each k", "#0072B2", "D", 1.5),
         "prox": ("Proximity+, tuned at each k", "#56B4E9", "v", 1.5), "qvcache": ("QVCache (official), tuned at each k", "#009E73", "s", 1.5)}


def ours(w, b, k):
    d = RES / FINAL_ROOT / w / f"b{b}" if k == 10 else RES / OURS_ROOT / f"k{k}" / w / f"b{b}"
    v = [x for x in (TS_.sim(d / f"headline_s{s}" / "ogreedy.json") for s in (0, 1)) if x]
    return (float(np.mean([x[0] for x in v])), min(x[1] for x in v)) if v else None


def aker(w, b, k, mode):
    root = "aker_v2" if k == 10 else f"aker_v2_k{k}"
    cs = []
    for f in (RES / root / w / f"trace_b{b}").glob("*.json"):
        st = f.stem
        if (st.startswith("prox")) != (mode == "prox") or not (st.startswith("prox") or st.startswith("init_at")):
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


def qv(w, b, k):
    f = RES / ("qvcache_det" if k == 10 else f"qvcache_det_k{k}") / w / f"b{b}" / "final.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return 100 * float(np.mean(d["hit_rate"])), float(np.mean(d["retention"]))


def point(tech, w, b, k):
    if tech == "ours":
        return ours(w, b, k)
    if tech in ("aker", "prox"):
        return aker(w, b, k, tech)
    return qv(w, b, k)


def main():
    fig = plt.figure(figsize=(14.5, 5.2))
    outer = fig.add_gridspec(1, 3, wspace=0.28, left=0.06, right=0.98, top=0.86, bottom=0.2)
    rows = []
    for i, (title, w, b) in enumerate(CELLS):
        inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, i], height_ratios=[3.2, 1], hspace=0.08)
        ax = fig.add_subplot(inner[0])
        st = fig.add_subplot(inner[1], sharex=ax)
        for tech, (lab, col, mk, lw) in STYLE.items():
            pts = [(k, point(tech, w, b, k)) for k in KS]
            pts = [(k, p) for k, p in pts if p]
            if not pts:
                continue
            x = [KS.index(k) for k, _ in pts]
            ax.plot(x, [p[0] for _, p in pts], color=col, lw=lw, alpha=0.9)
            st.plot(x, [p[1] - T for _, p in pts], color=col, lw=0.8, alpha=0.6)
            for (k, p), xi in zip(pts, x):
                ok = p[1] >= T - TOL
                ax.plot(xi, p[0], marker=mk, ms=8, color=col, mfc=col if ok else "white", mew=1.6)
                st.plot(xi, p[1] - T, marker=mk, ms=4, color=col, mfc=col if ok else "white")
                rows.append(f"| {title} | {k} | {lab.split(' (')[0].split(',')[0]} | {p[0]:.1f} | {p[1]:.3f} |")
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25, lw=0.5)
        st.grid(alpha=0.25, lw=0.5)
        st.axhline(0, color="k", lw=0.8)
        st.axhspan(0, 0.1, color="#E8F4E8", alpha=0.6, lw=0)
        st.set_ylim(-0.12, 0.1)
        st.set_xticks(range(len(KS)))
        st.set_xticklabels([str(k) for k in KS])
        plt.setp(ax.get_xticklabels(), visible=False)
        if i == 0:
            ax.set_ylabel("hit rate (%)")
            st.set_ylabel("recall - T", fontsize=8)
        st.set_xlabel("k (results per query)")
    h = [plt.Line2D([], [], color=c, marker=m, lw=lw, ms=7) for (_, c, m, lw) in STYLE.values()]
    h.append(plt.Line2D([], [], color="k", marker="o", mfc="white", lw=0, ms=7))
    fig.legend(h, [v[0] for v in STYLE.values()] + ["hollow: recall below T - 0.01"], loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Hit rate at promised recall 0.9 for different k (exact backend)", fontsize=13)
    out = RES / "latest" / "varyk.png"
    fig.savefig(out, dpi=120)
    (RES / "latest" / "varyk_table.md").write_text("| cell | k | technique | hit % | recall of hits |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
