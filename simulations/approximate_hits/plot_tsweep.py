#!/usr/bin/env python3
"""T-sweep figure (11-28; results/latest/tsweep.png): hit rate against the promised recall T (0.8, 0.85, 0.9, 0.95) on six cells (1%
caches; MedRAG 100K 0.1%), exact backend, k = 10. Ours: the v7 default at each target (tsweep_v7_noaudcand[_s1]; T = 0.9: the headline runs;
TSWEEP_VERSION=v8: the v8 default, tsweep_v8[_s1] and final_v8);
mean of seeds 0 and 1, recall: the lower seed). Aker (adaptive thresholds) and Proximity+: the best hit rate among their tuned runs (aker_v2, bisection at each target) whose
mean recall over hits is >= T - 0.01. QVCache: its full-stream confirmation at each target (qvcache_det/<w>/b<b>/final_T<T>.json; 0.9:
final.json). Hollow: no setting reaches T - 0.01 (the highest-recall setting is drawn). Strip: recall of hits minus T.

  python3 simulations/approximate_hits/plot_tsweep.py
"""
import re
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec

RES = Path("simulations/approximate_hits/results")
CELLS = [("SPACEV, Zipf 0.6, 1%", "spacev-aker-0.6", "0.01"), ("SPACEV, Zipf 0.99, 1%", "spacev-aker-0.99", "0.01"),
         ("LAION-Prompts, 1%", "rc-diffusiondb", "0.01"), ("TriviaQA, Zipf 0.6, 1%", "triviaqa-ip-0.6", "0.01"),
         ("TriviaQA, Zipf 0.99, 1%", "triviaqa-ip-0.99", "0.01"), ("MedRAG-Zipf 100K, 0.1%", "medrag-ip-100k", "0.001")]
TS = (0.8, 0.85, 0.9, 0.95)
TOL = 0.01
import os as _os
# 11-29: TSWEEP_VERSION=v8 -> ours from final_v8 (T = 0.9) and tsweep_v8[_s1]; default v7 (final_v7_noaudcand, tsweep_v7_noaudcand[_s1])
VERSION = _os.environ.get("TSWEEP_VERSION", "v7")
OURS_ROOTS = {"v7": ("final_v7_noaudcand", ("tsweep_v7_noaudcand", "tsweep_v7_noaudcand_s1")),
              "v8": ("final_v8", ("tsweep_v8", "tsweep_v8_s1")),
              "v9": ("final_v9", ("tsweep_v9", "tsweep_v9_s1"))}[VERSION]
STYLE = {"ours": (f"Ours ({VERSION} default; 2 seeds)", "#D55E00", "o", 2.4), "aker": ("Aker (adaptive thresholds), tuned to each T", "#0072B2", "D", 1.5),
         "prox": ("Proximity+, tuned to each T", "#56B4E9", "v", 1.5), "qvcache": ("QVCache (official), tuned to each T", "#009E73", "s", 1.5)}


def sim(f):
    if not f.exists():
        return None
    L = json.loads(f.read_text())["log"]
    n, s = sum(b["n"] for b in L), sum(b["served"] for b in L)
    return 100 * s / n, sum(b["served_retention_sum"] for b in L) / max(s, 1)


def aker_best(w, b, mode, T):
    cs = []
    for f in (RES / "aker_v2" / w / f"trace_b{b}").glob("*.json"):
        m = re.match(r"(prox|init_at[0-9.]+)_([0-9.e-]+)$", f.stem)
        if not m or (m.group(1) == "prox") != (mode == "prox"):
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


def qv(w, b, T):
    f = RES / "qvcache_det" / w / f"b{b}" / ("final.json" if abs(T - 0.9) < 1e-9 else f"final_T{T:g}.json")
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return 100 * float(np.mean(d["hit_rate"])), float(np.mean(d["retention"]))


def point(tech, w, b, T):
    if tech == "ours":
        # 11-28: mean of seeds 0 and 1 (hit rate: mean; recall: the lower of the two, so the strip never hides a miss)
        if abs(T - 0.9) < 1e-9:
            fs = [RES / OURS_ROOTS[0] / w / f"b{b}" / f"headline_s{s_}" / "ogreedy.json" for s_ in (0, 1)]
        else:
            fs = [RES / r / f"T{T:g}" / w / f"b{b}" / "ogreedy.json" for r in OURS_ROOTS[1]]
        v = [x for x in (sim(f) for f in fs) if x]
        return (float(np.mean([x[0] for x in v])), min(x[1] for x in v)) if v else None
    if tech in ("aker", "prox"):
        return aker_best(w, b, tech, T)
    return qv(w, b, T)


def main():
    fig = plt.figure(figsize=(14.5, 8.8))
    outer = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.28, left=0.06, right=0.98, top=0.9, bottom=0.12)
    for i, (title, w, b) in enumerate(CELLS):
        inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[i // 3, i % 3], height_ratios=[3.2, 1], hspace=0.08)
        ax, st = fig.add_subplot(inner[0]), None
        st = fig.add_subplot(inner[1], sharex=ax)
        for tech, (lab, col, mk, lw) in STYLE.items():
            pts = [(T, point(tech, w, b, T)) for T in TS]
            pts = [(T, p) for T, p in pts if p]
            if not pts:
                continue
            ax.plot([T for T, _ in pts], [p[0] for _, p in pts], color=col, lw=lw, alpha=0.9)
            st.plot([T for T, _ in pts], [p[1] - T for T, p in pts], color=col, lw=0.8, alpha=0.6)
            for T, p in pts:
                ok = p[1] >= T - TOL
                ax.plot([T], [p[0]], marker=mk, ms=7, mfc=col if ok else "white", mec=col, mew=1.5, ls="none")
                st.plot([T], [p[1] - T], marker=mk, ms=4.5, mfc=col if ok else "white", mec=col, ls="none")
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelbottom=False, labelsize=8)
        if i % 3 == 0:
            ax.set_ylabel("hit rate (%)", fontsize=9)
            st.set_ylabel("recall - T", fontsize=8)
        st.axhline(0, color="k", lw=0.8)
        st.axhspan(-TOL, 0.2, color="#2ca02c", alpha=0.08, lw=0)
        st.set_ylim(-0.12, 0.08)
        st.set_xticks(TS)
        st.set_xticklabels([f"{T:g}" for T in TS], fontsize=8)
        st.tick_params(labelsize=7)
        st.grid(alpha=0.25, lw=0.5)
    handles = [plt.Line2D([], [], color=c, marker=m, lw=l, label=lab) for lab, c, m, l in STYLE.values()]
    handles.append(plt.Line2D([], [], color="k", marker="o", mfc="white", ls="none", label="hollow: recall below T - 0.01"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle("Hit rate at each promised recall T (exact backend, k = 10)", fontsize=12, y=0.975)
    fig.text(0.5, 0.06, "promised recall T (mean recall over hits)", ha="center", fontsize=10)
    out = RES / "latest" / "tsweep.png"
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
