#!/usr/bin/env python3
"""Throughput figure, current design (11-27; results/latest/throughput.png): closed-loop throughput (16 clients, 8 real DiskANN
processes; throughput_replay.py) as a speedup over DiskANN alone, against cache size, one panel per workload.

Arms per cell (results/throughput/replay_<tag>_<w>_b<b>.json, final_replay_jobs.py final ... --tag v3short): DiskANN alone (none), ours
(age-aware credit) and ours + debt technique (their misses search deeper for candidate lists, audited hits are background searches, and
the vectors of newly cached entries are re-read from disk), QVCache (official), Aker, Proximity+. First version: 20,000 queries per arm.
Also writes results/latest/throughput_table.md (QPS, hit rate, audits and vector re-reads per query, p99).

  python3 simulations/approximate_hits/plot_throughput_v2.py [--tag v3short]
"""
import json
import glob
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("simulations/approximate_hits/results")
PANELS = [("SPACEV, Zipf 0.6", "spacev-aker-0.6"), ("SPACEV, Zipf 0.99", "spacev-aker-0.99"),
          ("LAION-Prompts", "rc-diffusiondb"), ("TriviaQA, Zipf 0.6", "triviaqa-ip-0.6"),
          ("TriviaQA, Zipf 0.99", "triviaqa-ip-0.99"), ("MedRAG-Zipf 100K", "medrag-ip-100k")]
STYLE = {"ours": ("Ours", "#D55E00", "o"), "ours_debt": ("Ours + debt technique (v6)", "#E69F00", "*"),
         "aker": ("Aker (adaptive thresholds)", "#0072B2", "D"), "proximity": ("Proximity+", "#56B4E9", "v"),
         "qvcache_official": ("QVCache (official)", "#009E73", "s")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3short")
    ap.add_argument("--backend-name", default="DiskANN", help="11-28: pgvector for the pgvector replays (--tag pg): SPACEV panels only, "
                    "written to throughput_pg.png / throughput_pg_table.md")
    a = ap.parse_args()
    pg = a.backend_name == "pgvector"
    panels = PANELS[:2] if pg else PANELS
    stem = "throughput_pg" if pg else "throughput"
    data = {}
    for f in glob.glob(str(RES / "throughput" / f"replay_{a.tag}_*_b*.json")):
        name = Path(f).stem[len(f"replay_{a.tag}_"):]
        w, b = name.rsplit("_b", 1)
        arms = {x["arm"]: x for x in json.loads(Path(f).read_text())}
        data.setdefault(w, {})[float(b)] = arms
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), squeeze=False) if pg else plt.subplots(2, 3, figsize=(15, 8.4), squeeze=False)
    ncol = axes.shape[1]
    lines = [f"| cell | {a.backend_name} QPS | arm | QPS | speedup | hit % | audits / query | re-reads / query | p99 ms |", "|" + "---|" * 9]
    for i, (title, w) in enumerate(panels):
        ax = axes[i // ncol, i % ncol]
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.axhline(1.0, color="gray", ls="--", lw=1.2, label=f"{a.backend_name} alone (1x)")
        d = data.get(w, {})
        if not d:
            ax.text(0.5, 0.5, "replays pending", transform=ax.transAxes, ha="center")
            continue
        bs = sorted(d)
        for key, (lab, col, mk) in STYLE.items():
            pts = [(b, d[b][key]["qps"] / d[b]["none"]["qps"]) for b in bs if key in d[b] and "none" in d[b]]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, lw=1.8 if key == "ours" else 1.3, label=lab)
        for b in bs:
            for key, x in sorted(d[b].items()):
                n = max(x["n"], 1)
                lines.append(f"| {w} {100 * b:g}% | {d[b]['none']['qps']:.1f} | {key} | {x['qps']:.1f} | "
                             f"{x['qps'] / d[b]['none']['qps']:.2f} | {100 * x['hit_rate']:.1f} | {x.get('audits', 0) / n:.3f} | "
                             f"{x.get('vector_rereads', 0) / n:.1f} | {x['p99_ms']:.0f} |")
        ax.set_xscale("log")
        ax.set_xticks(bs)
        ax.set_xticklabels([f"{100 * b:g}%" for b in bs], fontsize=8)
        ax.minorticks_off()
        ax.grid(alpha=0.25, lw=0.5)
        if i % ncol == 0:
            ax.set_ylabel(f"throughput speedup over {a.backend_name} alone")
    h, l = [], []
    for ax in axes.ravel():
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=3 if pg else 4, fontsize=8.5, frameon=False)
    if pg:
        fig.suptitle("Closed-loop throughput in front of pgvector (HNSW; 16 GB container, 128 kB shared buffers as in the Aker paper; "
                     "16 clients, 8 connections),\nspeedup over pgvector alone; last 20,000 queries of each stream", fontsize=9, y=0.995)
        fig.tight_layout(rect=(0, 0.12, 1, 0.92))
    else:
        ns = sorted({x["n"] for dw in data.values() for arms in dw.values() for x in arms.values()})
        nq = f"{ns[0]:,}" if len(ns) == 1 else f"{ns[0]:,}-{ns[-1]:,}"
        fig.suptitle(f"Closed-loop throughput (16 clients, 8 DiskANN processes; data on an EBS volume), speedup over DiskANN alone; "
                     f"replays of the timed runs ({a.tag}: {nq} requests per arm)", fontsize=9.5, y=0.995)
        fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    out = RES / "latest" / f"{stem}.png"
    fig.savefig(out, dpi=120)
    (RES / "latest" / f"{stem}_table.md").write_text("\n".join(lines) + "\n")
    print("wrote", out, "cells:", sum(len(v) for v in data.values()))


if __name__ == "__main__":
    main()
