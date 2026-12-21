#!/usr/bin/env python3
"""Timing figure, current design (11-27; results/latest/timing.png): speedup in mean latency per query over DiskANN alone against
cache size, one panel per workload,
in front of the same tuned DiskANN (recall@10 0.95). Every system is composed the same way from its own timed run: latency of a query
= its measured cache-path time + (if it is a miss) DiskANN's mean measured time for the workload.

Lines: DiskANN alone; ours (age-aware credit: results/final_agesplit/<w>/b<b>/timed) and with the debt technique (timed_debt);
Aker and Proximity+ (results/final_aker/<w>/b<b>/{aker,prox}_timed); QVCache (results/qvcache_det/<w>/b<b>/runs/timed_*); and,
dashed, what our hit rate would give if deciding and serving a hit cost nothing: (1 - hit rate) x DiskANN's mean.
Cache-path times were measured on a loaded machine (load 70-130); DiskANN's on a quiet one.
Also writes results/latest/timing_table.md: per cell, hit rate, decide / serve time and mean latency of every system.

  python3 simulations/approximate_hits/plot_timing_v2.py
"""
import glob
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("simulations/approximate_hits/results")
import os as _os
# 11-27: TIMING_OURS_ROOT=final_v7_noaudcand (the v7 default with PQ shells) TIMING_DEBT_SUB=none (no second ours line)
OURS_ROOT = _os.environ.get("TIMING_OURS_ROOT", "final_agesplit")
DEBT_SUB = _os.environ.get("TIMING_DEBT_SUB", "timed_debt")
OURS_LABEL = _os.environ.get("TIMING_OURS_LABEL", "Ours (age-aware credit)")
PANELS = [("SPACEV, Zipf 0.6", "spacev-aker-0.6"), ("SPACEV, Zipf 0.99", "spacev-aker-0.99"),
          ("LAION-Prompts", "rc-diffusiondb"), ("TriviaQA, Zipf 0.6", "triviaqa-ip-0.6"),
          ("TriviaQA, Zipf 0.99", "triviaqa-ip-0.99"), ("MedRAG-Zipf 100K", "medrag-ip-100k")]
STYLE = {"ours": (OURS_LABEL, "#D55E00", "o", "-"), "ours_debt": ("Ours + debt technique", "#E69F00", "*", "-"),
         "aker": ("Aker (adaptive thresholds)", "#0072B2", "D", "-"), "prox": ("Proximity+", "#56B4E9", "v", "-"),
         "qvcache": ("QVCache (official)", "#009E73", "s", "-"), "free": ("Ours if deciding and serving were free: 1 / (1 - hit rate)", "#D55E00", "", ":")}


def load(f):
    f = Path(f)
    if not f.exists() or (f.name == "ogreedy.json" and not (f.parent / "DONE").exists()):
        return None
    return json.loads(f.read_text())


def stats(r, back):
    t = r["timing"]
    hit = np.asarray(t["hit"], bool)
    dt = np.asarray(t["dt_ms"], float)
    lat = dt + np.where(hit, 0.0, back)
    out = {"hit": hit.mean(), "mean": lat.mean(), "dt_hit": dt[hit].mean() if hit.any() else 0.0, "dt_miss": dt[~hit].mean()}
    sh, sm = t.get("stage_ms_hit"), t.get("stage_ms_miss")
    if sh and sm:
        out["decide"] = sum(sm.get(k, 0.0) for k in ("knn", "balls", "shell", "model"))
        out["serve"] = sh.get("serve", 0.0)
    return out


def cell(w, b):
    o = load(RES / OURS_ROOT / w / f"b{b:g}" / "timed" / "ogreedy.json")
    if o is None:
        return None
    back = float(np.mean(np.load(o["args"]["timing_compose"]))) * 1e3
    row = {"backend": back, "ours": stats(o, back)}
    od = None if DEBT_SUB == "none" else load(RES / OURS_ROOT / w / f"b{b:g}" / DEBT_SUB / "ogreedy.json")
    if od is not None:
        row["ours_debt"] = stats(od, back)
    for m in ("aker", "prox"):
        r = load(RES / "final_aker" / w / f"b{b:g}" / f"{m}_timed" / "aker.json")
        if r is not None:
            row[m] = stats(r, back)
    qv = [x for x in sorted(glob.glob(str(RES / "qvcache_det" / w / f"b{b:g}" / "runs" / "timed_*.json"))) if not x.endswith(".perq.json")]
    if qv:
        row["qvcache"] = stats(json.loads(Path(qv[0]).read_text()), back)
    row["free"] = {"mean": (1 - row["ours"]["hit"]) * back, "hit": row["ours"]["hit"]}
    return row


def main():
    data = {}
    for _, w in PANELS:
        bs = sorted({float(Path(f).parts[-3][1:]) for f in glob.glob(str(RES / OURS_ROOT / w / "b*" / "timed" / "ogreedy.json"))})
        data[w] = {b: c for b in bs if (c := cell(w, b)) is not None}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), squeeze=False)
    for i, (title, w) in enumerate(PANELS):
        ax = axes[i // 3, i % 3]
        d = data[w]
        if not d:
            ax.set_title(title)
            continue
        bs = sorted(d)
        back = d[bs[0]]["backend"]
        ax.axhline(1.0, color="gray", ls="--", lw=1.2, label="DiskANN alone (1x)")
        for key, (lab, col, mk, ls) in STYLE.items():
            pts = [(b, back / d[b][key]["mean"]) for b in bs if key in d[b]]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk or None, ls=ls, lw=1.8 if key == "ours" else 1.3,
                        label=lab, ms=6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(bs)
        ax.set_xticklabels([f"{100 * b:g}%" for b in bs], fontsize=8)
        ax.minorticks_off()
        ymax = max([1.0] + [back / d[b][k]["mean"] for b in bs for k in STYLE if k in d[b]])
        ymin = min([1.0] + [back / d[b][k]["mean"] for b in bs for k in STYLE if k in d[b]])
        ax.set_ylim(ymin * 0.9, ymax * 1.25)
        ticks = [t_ for t_ in (0.8, 0.9, 1, 1.25, 1.5, 2, 3, 5, 10, 20, 50) if ymin * 0.9 <= t_ <= ymax * 1.25]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t_:g}x" for t_ in ticks], fontsize=8)
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.grid(alpha=0.25, lw=0.5)
        if i % 3 == 0:
            ax.set_ylabel("speedup over DiskANN alone (mean latency)")
        for b in bs:                                   # our hit rate under each size
            ax.annotate(f"{100 * d[b]['ours']['hit']:.0f}%", (b, back / d[b]["ours"]["mean"]), xytext=(0, -12),
                        textcoords="offset points", ha="center", fontsize=7, color=STYLE["ours"][1])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    fig.suptitle("Speedup in mean latency per query over DiskANN alone (recall@10 0.95), single client; cache-path time measured per "
                 "query (loaded machine), misses charged DiskANN's mean time. Numbers under our points: our hit rate.", fontsize=9.5, y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    out = RES / "latest" / "timing.png"
    fig.savefig(out, dpi=120)
    lines = ["| cell | DiskANN ms | ours hit % | decide ms | serve ms (per hit) | ours ms | ours+debt ms | Aker hit % / ms | Proximity+ hit % / ms |"
             " QVCache hit % / ms | free-path ms |", "|" + "---|" * 11]
    for _, w in PANELS:
        for b, c in sorted(data[w].items()):
            o = c["ours"]
            f = lambda k: "-" if k not in c else f"{100 * c[k]['hit']:.1f} / {c[k]['mean']:.2f}"
            lines.append(f"| {w} {100 * b:g}% | {c['backend']:.2f} | {100 * o['hit']:.1f} | {o.get('decide', float('nan')):.2f} | "
                         f"{o.get('serve', float('nan')):.2f} | {o['mean']:.2f} | {c['ours_debt']['mean'] if 'ours_debt' in c else float('nan'):.2f} | "
                         f"{f('aker')} | {f('prox')} | {f('qvcache')} | {c['free']['mean']:.2f} |")
    (RES / "latest" / "timing_table.md").write_text("\n".join(lines) + "\n")
    print("wrote", out, "and timing_table.md")


if __name__ == "__main__":
    main()
