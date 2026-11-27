#!/usr/bin/env python3
"""
DRAFT of the headline figure (context doc 9e): hit rate against cache size, one panel per
workload, one line per technique, every technique compared at the SAME promised recall.

Per panel (workload) and budget, each technique contributes one point:
  - the best hit rate among its settings that reach retention >= T - TOL (T = 0.9, TOL = 0.01
    so noise does not flip a 0.899); if no setting reaches it, the setting with the highest
    retention, drawn as a HOLLOW marker with its retention printed;
  - ours and LRU: mean of the seeds that exist (bars = min / max); the baselines' settings are
    tuned and measured on seed 0 (fresh-seed re-runs of the best settings are still pending).
A thin strip under each panel shows retention - T for the plotted points (how far off).
The right axis converts hit rate into the end-to-end speedup bound 1 / (1 - hit rate).
Real Aker code where we have it (SPACEV, TriviaQA, real query log); the reimplementation of
Aker on ESCI; QVCache is always our reimplementation (no public code).

  .venv/bin/python simulations/approximate_hits/plot_headline.py [--out FILE]
"""

import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec

RES = Path("simulations/approximate_hits/results")
import os as _os0
_CAND_LABEL = _os0.environ.get("HEADLINE_OURS2_LABEL", "Ours, candidate design")
T, TOL = 0.9, 0.01
BUDGETS = [0.003, 0.01, 0.03, 0.1]
STYLE = {"aker_paper": ("Aker, its paper's default settings (not tuned to the target)", "#0072B2", "D", 1.1),
         "qvcache_paper": ("QVCache, its paper's settings and D rule (not tuned to the target)", "#009E73", "s", 1.1),
         "ours": ("Ours (calibrated)", "#D55E00", "o", 2.6),
         "ours_drift": ("Ours, drift handling (timing)", "#CC79A7", "o", 1.8),
         "ours_online": ("Ours, continuous greedy", "#7F3F00", "P", 1.8),
         "lru": ("LRU", "#6B6B6B", "^", 1.6),
         "aker": ("Aker (adaptive thresholds), tuned to the target", "#0072B2", "D", 1.6),
         "proximity": ("Proximity+ (fixed global threshold), tuned to the target", "#56B4E9", "v", 1.6),
         "qvcache": ("QVCache (official code, deterministic build), tuned to the target", "#009E73", "s", 1.6),
         "ours_final": (_os0.environ.get("HEADLINE_OURS_LABEL", "Ours (calibrated hit test, continuous greedy, final config)"), "#D55E00", "o", 2.4),
         "ours_cand": (_CAND_LABEL, "#E69F00", "*", 1.8)}
JITTER = {"ours_final": 1.02, "ours_cand": 0.97, "ours": 1.0, "ours_drift": 1.04, "ours_online": 0.97, "lru": 0.93, "aker": 1.07, "proximity": 1.10, "qvcache": 1.14, "aker_paper": 1.07, "qvcache_paper": 1.14}     # x offsets (log axis)
# (title, prep, stream, uses real Aker?)
# 11-27: the chosen workloads only (Jialin, 11-26: TriviaQA, SPACEV, MedRAG, LAION-Prompts; Zipf 0.6 and 0.99 for TriviaQA and
# SPACEV; MedRAG 100K is the version used). Dropped: Zipf 0.3, TripClick, MedRAG 10K.
LAYOUT = [
    [("SPACEV, Zipf 0.6", "spacev-aker-0.6", "trace", True),
     ("SPACEV, Zipf 0.99", "spacev-aker-0.99", "trace", True),
     ("LAION-Prompts (DiffusionDB prompts, LAION-10M)", "rc-diffusiondb", "trace", True)],
    [("TriviaQA, Zipf 0.6", "triviaqa-ip-0.6", "trace", True),
     ("TriviaQA, Zipf 0.99", "triviaqa-ip-0.99", "trace", True),
     ("MedRAG-Zipf 100K (LLM-reworded repeats)", "medrag-ip-100k", "trace", True, [0.0001, 0.0003, 0.001, 0.003])],
]
import os as _os
SHOW_FINAL = bool(_os.environ.get("HEADLINE_FINAL", "1") != "0")   # doc 9at: the final config's line (HEADLINE_FINAL=0 hides it)
# 11-27: lines of earlier designs (ours from results/online, continuous greedy before the final config) and the papers' default
# settings are hidden unless HEADLINE_LEGACY=1
SHOW_LEGACY = bool(_os.environ.get("HEADLINE_LEGACY", "0") == "1")
# 11-27 (Jialin): the papers' own settings ("untuned": not tuned to the recall target) are back in the default view, to show how low
# their recall can be: Aker at its defaults (alpha_T .25, alpha_L 1.1, initial threshold min distance / 4, no reserve; aker_v2
# init_at0.25_0.25) and the official QVCache at its paper's settings with its D rule (qv_untuned.py -> qvcache_det/.../untuned.json).
# HEADLINE_UNTUNED=0 hides them. The strip under each panel then shows the recall itself (0-1), not recall - 0.9.
SHOW_UNTUNED = bool(_os.environ.get("HEADLINE_UNTUNED", "1") != "0")
LABEL_RECALL = False     # print the best recall next to hollow points (old draft style)
OURS_NAMES = ["greedy_score_rebuild", "greedy_none", "static_default"]
LRU_NAMES = ["lru_k10_none", "lru_k20_none", "lru_k20_all"]     # configurations kept at every budget


def v6(path):
    """HEADLINE_V6=1 (doc 9ah): the per-request rerun of a result (results/online_v6/, LRU / QVCache on the
    workloads with same-batch repeats) when it exists."""
    import os
    if os.environ.get("HEADLINE_V6") and "online" in path.parts:
        p6 = Path(*[("online_v6" if x == "online" else x) for x in path.parts])
        if p6.exists():
            return p6
    return path


def sim_stats(path):
    """(hit rate %, mean retention of hits) of a simulator result, or None."""
    path = v6(path)
    if not path.exists():
        return None
    log = json.loads(path.read_text())["log"]
    n = sum(b["n"] for b in log)
    s = sum(b["served"] for b in log)
    if n == 0 or s == 0:
        return None
    return 100.0 * s / n, sum(b["served_retention_sum"] for b in log) / s


def sim_dir(prep, stream, budget, seed):
    default = 0.1 if prep.startswith("esci") else 0.01
    suffix = "" if budget == default else f"_b{budget:g}"
    return RES / "online" / prep / f"r2_{stream}{suffix}_s{seed}"


def candidate(name, runs):
    """runs: list of (hit, ret) over seeds -> a candidate setting."""
    h = [r[0] for r in runs]
    r = [r[1] for r in runs]
    return {"name": name, "hit": float(np.mean(h)), "hit_lo": min(h), "hit_hi": max(h),
            "ret": float(np.mean(r)), "n": len(runs)}


def pick(cands):
    """Best hit rate among settings reaching T - TOL; else the highest retention (hollow)."""
    if not cands:
        return None
    ok = [c for c in cands if c["ret"] >= T - TOL]
    best = max(ok, key=lambda c: c["hit"]) if ok else max(cands, key=lambda c: c["ret"])
    return dict(best, ok=bool(ok), n_settings=len(cands))


def collect(prep, stream, budget, real_aker):
    out = {}
    # ours and LRU: seeds 0 and 1
    for tech, names in (("ours", OURS_NAMES), ("lru", LRU_NAMES), ("ours_online", ["ogreedy_utility"])):
        cands = []
        for name in names:
            runs = [sim_stats(sim_dir(prep, stream, budget, s) / f"{name}.json") for s in (0, 1)]
            runs = [r for r in runs if r]
            if runs:
                cands.append(candidate(name, runs))
        if tech == "ours" and cands:
            cands = cands[:1]       # the first available form of our method (they agree on stable streams)
        out[tech] = pick(cands)
    d0 = sim_dir(prep, stream, budget, 0)
    # QVCache (reimplementation); Aker: real code if available, else the reimplementation
    cands = []
    for f in sorted(d0.glob("qvcache_*.json")) if d0.exists() else []:
        r = sim_stats(f)
        if r:
            cands.append(candidate(f.stem, [r]))
    out["qvcache"] = pick(cands)
    cands = []
    if real_aker:
        # every real-Aker setting: the original grid (at*_d*), the tuned Standard settings
        # (at*_al*_d5) and Proximity mode (prox*_d5), doc 9j
        for f in sorted((RES / "aker_real" / prep / f"trace_b{budget:g}").glob("*.json")):
            s = json.loads(f.read_text())["summary"]
            cands.append(candidate(f.stem, [(100 * s["hit_rate"], s["retention_vs_backend"])]))
    else:
        for f in sorted(d0.glob("aker_*.json")) if d0.exists() else []:
            r = sim_stats(f)
            if r:
                cands.append(candidate(f.stem, [r]))
    out["aker"] = pick(cands)
    # 11-26: bisection-tuned runs (aker_tune.py, reserve 0): Aker's adaptive thresholds (initial threshold exposed) and Proximity+ apart
    av2 = RES / "aker_v2" / prep / f"trace_b{budget:g}"
    if av2.exists():
        ca, cp = [], []
        for f in sorted(av2.glob("*.json")):
            try:
                sm = json.loads(f.read_text())["summary"]
            except Exception:
                continue
            (cp if f.stem.startswith("prox") else ca).append(candidate(f.stem, [(100 * sm["hit_rate"], sm["retention_vs_backend"])]))
        out["aker"], out["proximity"] = pick(ca), pick(cp)
    # the papers' own settings (doc 9q): Aker's default (alpha_T .25, alpha_L 1.1, no reserve);
    # QVCache's procedure for D (4 mini-indexes, PCA 16 x 8 buckets, alpha .9; D raised from 0
    # until the hit ratio stops improving meaningfully, here: < 5% relative gain to the next D)
    # doc 9at: the final-config sweep (results/final/<prep>/b<size>/headline, one seed); shown only where it ran
    out["ours_final"] = None
    root = _os.environ.get("HEADLINE_OURS", "final")     # 11-27: e.g. final_agesplit (sub-folders headline_s0 / headline_s1)
    subs = ("headline", "headline_s1") if root == "final" else ("headline_s0", "headline_s1")
    runs_f = [sim_stats(RES / root / prep / f"b{budget:g}" / d / "ogreedy.json") for d in subs]
    runs_f = [x for x in runs_f if x]
    if runs_f and SHOW_FINAL:
        out["ours_final"] = pick([candidate("final", runs_f)])
    out["ours_cand"] = None
    root2 = _os.environ.get("HEADLINE_OURS2")           # 11-27: a candidate design next to the current one
    if root2:
        runs_c = [sim_stats(RES / root2 / prep / f"b{budget:g}" / d / "ogreedy.json") for d in ("headline_s0", "headline_s1")]
        runs_c = [x for x in runs_c if x]
        if runs_c:
            out["ours_cand"] = pick([candidate("cand", runs_c)])
    out["aker_paper"] = None
    f = RES / "aker_real" / prep / f"trace_b{budget:g}" / "at0.25_d0.json"
    f2 = RES / "aker_v2" / prep / f"trace_b{budget:g}" / "init_at0.25_0.25.json"     # 11-27: the current harness at Aker's defaults
    if f2.exists():
        f = f2
    if real_aker and f.exists():
        sm = json.loads(f.read_text())["summary"]
        out["aker_paper"] = pick([candidate(f.stem, [(100 * sm["hit_rate"], sm["retention_vs_backend"])])])
    qv = []
    for f in d0.glob("qvcache_D*_m4_r16x8.json") if d0.exists() else []:
        r = sim_stats(f)
        if r:
            qv.append((float(f.stem.split("_D")[1].split("_")[0]), f.stem, r))
    qv.sort()
    out["qvcache_paper"] = None
    if qv:
        i = 0
        while i + 1 < len(qv) and qv[i + 1][2][0] >= 1.05 * max(qv[i][2][0], 1e-9):
            i += 1
        out["qvcache_paper"] = pick([candidate(qv[i][1], [qv[i][2]])])
    # the official QVCache code (qv_stage2.py: tuned on a prefix, reported from fresh full-stream runs) replaces the reimplementation
    if (RES / "qvcache_det" / prep).exists():
        out["qvcache"] = out["qvcache_paper"] = None
        f = RES / "qvcache_det" / prep / f"b{budget:g}" / "final.json"
        if f.exists():
            d = json.loads(f.read_text())
            h = [100 * x for x in d["hit_rate"]]
            r = float(np.mean(d["retention"]))
            out["qvcache"] = {"name": d["setting"], "hit": float(np.mean(h)), "hit_lo": min(h), "hit_hi": max(h), "ret": r,
                              "n": len(h), "ok": bool(r >= T - TOL), "n_settings": 1}
        f = RES / "qvcache_det" / prep / f"b{budget:g}" / "untuned.json"      # 11-27: its paper's settings (qv_untuned.py)
        if f.exists():
            d = json.loads(f.read_text())
            h, r = 100 * d["hit_rate"], float(d["retention"])
            out["qvcache_paper"] = {"name": d["setting"], "hit": h, "hit_lo": h, "hit_hi": h, "ret": r, "n": 1,
                                    "ok": bool(r >= T - TOL), "n_settings": 1}
    return out


def draw_panel(fig, outer, title, data, ymax_pad=1.18, speedup_axis=False, first_col=False):
    inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer, height_ratios=[3.3, 1], hspace=0.07)
    ax = fig.add_subplot(inner[0])
    st = fig.add_subplot(inner[1], sharex=ax)
    techs = ("aker_paper", "qvcache_paper", "qvcache", "aker", "proximity", "ours_online", "ours", "ours_final") if SHOW_LEGACY \
        else ((("aker_paper", "qvcache_paper") if SHOW_UNTUNED else ()) + ("qvcache", "aker", "proximity", "ours_final", "ours_cand"))
    off = 0.0 if SHOW_UNTUNED else T             # strip: recall itself (untuned lines shown) or recall - T
    for tech in techs:
        label, col, mk, lw = STYLE[tech]
        paper = tech.endswith("_paper")
        pts = [(b * JITTER[tech], data[b][tech]) for b in sorted(data) if data[b].get(tech)]
        if not pts:
            continue
        for (x0, p0), (x1, p1) in zip(pts[:-1], pts[1:]):
            both = p0["ok"] and p1["ok"]
            ax.plot([x0, x1], [p0["hit"], p1["hit"]], color=col, lw=lw if both else 1.1,
                    ls=(0, (5, 2.5)) if paper else ("-" if both else (0, (1.5, 2.5))),
                    alpha=0.9 if both else 0.55, zorder=3 if tech == "ours" else 2)
            st.plot([x0, x1], [p0["ret"] - off, p1["ret"] - off], color=col, lw=0.8, alpha=0.5,
                    ls=(0, (5, 2.5)) if paper else "-")
        for x, p in pts:
            face = col if p["ok"] else "white"
            ms = 8 if tech == "ours" else 6.5
            if p["n"] > 1:
                ax.errorbar([x], [p["hit"]], yerr=[[p["hit"] - p["hit_lo"]], [p["hit_hi"] - p["hit"]]],
                            color=col, capsize=2, lw=1)
            ax.plot([x], [p["hit"]], marker=mk, ms=ms * (0.75 if paper else 1), mfc=face, mec=col,
                    mew=1.6, ls="none", zorder=5, alpha=1.0 if p["ok"] else 0.6)
            st.plot([x], [p["ret"] - off], marker=mk, ms=5 * (0.8 if paper else 1), mfc=face, mec=col, mew=1.2, ls="none")
            if not p["ok"] and LABEL_RECALL:
                ax.annotate(f"recall {p['ret']:.2f}".replace("0.", "."), (x, p["hit"]), xytext=(8, -2),
                            textcoords="offset points", ha="left", fontsize=6.5, color=col)
    ax.set_xscale("log")
    bs = sorted(data)                   # the panel's cache sizes (MedRAG-Zipf: smaller ones)
    ax.set_xlim(bs[0] * 0.7, bs[-1] * 1.6)
    allhit = [data[b][t]["hit_hi"] for b in bs for t in STYLE if data[b].get(t)]
    ax.set_ylim(0, max(allhit + [1.0]) * ymax_pad)
    ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
    ax.tick_params(labelbottom=False, labelsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    if first_col:
        ax.set_ylabel("hit rate (%)", fontsize=9)
    if speedup_axis:
        sec = ax.secondary_yaxis("right", functions=(lambda h: 1.0 / (1.0 - np.minimum(h, 99.0) / 100.0),
                                                      lambda s: 100.0 * (1.0 - 1.0 / np.maximum(s, 1.0))))
        ymax = ax.get_ylim()[1]
        ticks = [v for v in (1.1, 1.25, 1.5, 2, 3, 5, 10) if 100 * (1 - 1 / v) <= min(ymax, 98)]
        sec.set_yticks(ticks)
        sec.set_yticklabels([f"{v:g}x" for v in ticks])
        sec.set_ylabel("speedup bound 1/(1-h)", fontsize=8)
        sec.tick_params(labelsize=7)
    if SHOW_UNTUNED:                    # recall itself: the target band, and room for the untuned baselines' low recall
        lo = min([0.4] + [data[b][t]["ret"] for b in bs for t in techs if data[b].get(t)])
        lo = max(0.0, np.floor((lo - 0.05) * 10) / 10)
        st.axhspan(T - TOL, 1.0, color="#2ca02c", alpha=0.08, lw=0)
        st.axhline(T, color="black", lw=0.8)
        st.set_ylim(lo, 1.02)
        tk = [v for v in (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0) if v >= lo]
        st.set_yticks(tk)
        st.set_yticklabels([f"{v:g}".lstrip("0") or "0" for v in tk])
    else:
        st.axhspan(-TOL, 0.2, color="#2ca02c", alpha=0.08, lw=0)
        st.axhline(0, color="black", lw=0.8)
        st.set_ylim(-0.36, 0.09)
        st.set_yticks([-0.3, -0.15, 0.0])
        st.set_yticklabels(["-.30", "-.15", "0"])
    st.tick_params(labelsize=7)
    st.set_xticks(bs)
    st.set_xticklabels([f"{b * 100:g}%" for b in bs], fontsize=8)
    st.minorticks_off()
    st.grid(alpha=0.25, lw=0.5)
    if first_col:
        st.set_ylabel("recall of hits" if SHOW_UNTUNED else "recall - 0.9", fontsize=8)
    return ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "latest" / "headline.png"))   # latest plots only (11-14)
    args = ap.parse_args()
    fig = plt.figure(figsize=(14.5, 4.4 * len(LAYOUT) + 1.0))
    outer = fig.add_gridspec(len(LAYOUT), 3, hspace=0.30, wspace=0.30, left=0.055, right=0.955, top=0.90,
                             bottom=0.15)
    for r, row in enumerate(LAYOUT):
        for c, cell in enumerate(row):
            title, prep, stream, real = cell[:4]
            data = {b: collect(prep, stream, b, real) for b in (cell[4] if len(cell) > 4 else BUDGETS)}
            draw_panel(fig, outer[r, c], title, data, speedup_axis=(c == 2), first_col=(c == 0))
    order = (["ours_final"] if SHOW_FINAL else []) + (["ours_cand"] if _os.environ.get("HEADLINE_OURS2") else []) + \
        (["ours", "ours_online", "aker", "proximity", "aker_paper", "qvcache", "qvcache_paper"] if SHOW_LEGACY
         else ["aker", "proximity", "qvcache"] + (["aker_paper", "qvcache_paper"] if SHOW_UNTUNED else []))
    handles = [plt.Line2D([], [], color=STYLE[t][1], marker=STYLE[t][2], lw=STYLE[t][3], ms=7, label=STYLE[t][0],
                          ls=(0, (5, 2.5)) if t.endswith("_paper") else "-") for t in order]
    handles += [plt.Line2D([], [], color="k", marker="o", ls="none", mfc="white", mew=1.6,
                           label="hollow: mean recall of hits below 0.89")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Hit rate at the same promised recall (0.9), exact backend, k = 10", fontsize=12, y=0.985)
    fig.text(0.5, 0.94, "Each point: best hit rate whose mean recall over hits is >= 0.89. Ours: mean of 2 seeds (bars: min / max); "
             "Aker / Proximity+ / QVCache: tuned to the target (bisection or grid + refinement), QVCache confirmed by full-stream runs."
             + ("\nDashed: Aker and QVCache at their papers' own settings, not tuned to the target (hollow: recall below 0.89). "
                "Strips: mean recall of hits." if SHOW_UNTUNED else " Strips: recall - 0.9."), ha="center", fontsize=8,
             linespacing=1.5)
    fig.text(0.5, 0.105, "cache size (fraction of the dataset, cached vectors)", ha="center", fontsize=10)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
