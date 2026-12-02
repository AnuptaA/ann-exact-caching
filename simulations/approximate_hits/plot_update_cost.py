#!/usr/bin/env python3
"""Update overhead (11-28; the role of the Aker paper's Fig. 15): what keeping each cache correct costs per database update, next to
DiskANN's own cost for the same update and a DiskANN search.

  ours        CPU time from the v7 data-change runs (data_v7_noaudcand/<w>/shell_<schedule>/<variant>_s0, cost.updates):
                apply  updating the cached entries (presence, the entries an update touches, memory upkeep), per changed vector
                       (inserts and deletes together; the simulator does not time them apart)
                probe  finding the entries an insert touches the way a real cache must: the distance from the inserted vector to every
                       entry's center, compared with the entry's outer radius (deletes use an id -> entries map: no distances)
              per insert = apply + probe, per delete = apply
  Aker, Proximity+   their own per-operation times (data_base/<w>/shell_<schedule>/{aker,aker_d10,prox}.json, mean_ms.write / delete;
              one thread)
  DiskANN     update_cost/diskann_<w>.json: an in-memory dynamic index (FreshVamana, one thread) of 200,000 vectors with the workload's
              graph degree; insert, delete mark, and consolidation per deleted vector (a lower bound for the full-size disk index)
  search      mean DiskANN search time per query of the timed runs (timing_compose of final_v7_noaudcand/<w>/b0.01/timed)

-> results/latest/update_cost.png, update_cost.md
  .venv-ann/bin/python simulations/approximate_hits/plot_update_cost.py      (UPDATE_COST_VERSION=v8: data_v8 / final_v8)
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("simulations/approximate_hits/results")
OUT = RES / "latest"
WORKLOADS = [("spacev-aker-0.6", "SPACEV (Zipf 0.6)"), ("triviaqa-ip-0.6", "TriviaQA (Zipf 0.6)")]
import os as _os
# 11-29: UPDATE_COST_VERSION=v8 -> ours from data_v8 (the v8 default: debt technique, no known-change hold, on both schedules)
VERSION = _os.environ.get("UPDATE_COST_VERSION", "v7")
DATA_ROOT = {"v7": "data_v7_noaudcand", "v8": "data_v8", "v9": "data_v9"}[VERSION]
OURS_VARIANT = {"v7": {"burst": "known_hold_debt", "gradual": "debt"}, "v8": {"burst": "debt", "gradual": "debt"},
                "v9": {"burst": "debt", "gradual": "debt"}}[VERSION]
FINAL_ROOT = {"v7": "final_v7_noaudcand", "v8": "final_v8", "v9": "final_v9"}[VERSION]


def ours(w, sched):
    f = RES / DATA_ROOT / w / f"shell_{sched}" / f"{OURS_VARIANT[sched]}_s0" / "ogreedy.json"
    U = json.loads(f.read_text())["cost"]["updates"]
    ev = sum(u["events"] for u in U)
    ins = sum(u.get("probe_inserts", 0) for u in U)
    apply_us = 1e6 * sum(u["cpu_s"] for u in U) / ev
    probe_us = 1e6 * sum(u.get("probe_cpu_s", 0) for u in U) / max(ins, 1)
    centers = float(np.mean([u.get("probe_centers", 0) for u in U]))
    return dict(apply=apply_us, probe=probe_us, insert=apply_us + probe_us, delete=apply_us, batches=len(U), events=ev,
                centers=centers)


def base(w, sched, arm):
    m = json.loads((RES / "data_base" / w / f"shell_{sched}" / f"{arm}.json").read_text())["summary"]["mean_ms"]
    return dict(insert=1e3 * m["write"], delete=1e3 * m["delete"])


def diskann(w):
    d = json.loads((RES / "update_cost" / f"diskann_{w}.json").read_text())
    return dict(insert=1e3 * d["insert_ms_mean"], delete=1e3 * (d["delete_mark_ms_mean"] + d["consolidate_ms_per_delete"]),
                mark=1e3 * d["delete_mark_ms_mean"], consolidate=1e3 * d["consolidate_ms_per_delete"], n0=d["n0"])


def search_ms(w):
    r = json.loads((RES / FINAL_ROOT / w / "b0.01" / "timed" / "ogreedy.json").read_text())
    return 1e3 * float(np.mean(np.load(r["args"]["timing_compose"])))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, md = {}, []
    md.append("Cost per database update (µs of CPU time; ours: summed over its threads; Aker, Proximity+ and DiskANN: one thread). "
              "Ours: updating the entries (per changed vector) + finding the entries an insert touches (per insert).\n")
    md.append("| | SPACEV insert | SPACEV delete | TriviaQA insert | TriviaQA delete |")
    md.append("|---|---|---|---|---|")
    for w, _ in WORKLOADS:
        rows[w] = {"DiskANN index": diskann(w)}
        for s in ("burst", "gradual"):
            rows[w][f"Ours ({s})"] = ours(w, s)
        for s in ("burst", "gradual"):
            rows[w][f"Aker ({s})"] = base(w, s, "aker")
            rows[w][f"Aker Δ10 ({s})"] = base(w, s, "aker_d10")
            rows[w][f"Proximity+ ({s})"] = base(w, s, "prox")
    names = list(rows[WORKLOADS[0][0]])
    for n in names:
        cells = []
        for w, _ in WORKLOADS:
            r = rows[w][n]
            if n.startswith("Ours"):
                cells += [f"{r['insert']:.0f} ({r['apply']:.0f} + {r['probe']:.0f})", f"{r['delete']:.0f}"]
            elif n.startswith("DiskANN"):
                cells += [f"{r['insert']:,.0f}", f"{r['delete']:,.0f} ({r['mark']:.0f} mark + {r['consolidate']:,.0f} consolidation)"]
            else:
                cells += [f"{r['insert']:.1f}", f"{r['delete']:.1f}"]
        md.append(f"| {n} | " + " | ".join(cells) + " |")
    md.append("| DiskANN search, per query (reference) | " + " | ".join(f"{1e3 * search_ms(w):,.0f} | " for w, _ in WORKLOADS) + "|")
    for w, lab in WORKLOADS:
        o, d = rows[w]["Ours (burst)"], rows[w]["DiskANN index"]
        og = rows[w]["Ours (gradual)"]
        md.append(f"\n{lab}: ours adds {100 * o['insert'] / d['insert']:.0f}% (burst) / {100 * og['insert'] / d['insert']:.0f}% "
                  f"(gradual) to DiskANN's own insert cost; probe over {o['centers']:.0f} / {og['centers']:.0f} entry centers. "
                  f"DiskANN measured on a {d['n0']:,}-vector graph (the full index costs more per insert).")
    (OUT / "update_cost.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    arms = [("DiskANN index", "#555555"), ("Ours (burst)", "#d62728"), ("Ours (gradual)", "#ff9896"), ("Aker (burst)", "#1f77b4"),
            ("Aker Δ10 (burst)", "#aec7e8"), ("Proximity+ (burst)", "#2ca02c")]
    for ax, (w, lab) in zip(axes, WORKLOADS):
        x = np.arange(2)
        wd = 0.8 / len(arms)
        for i, (n, c) in enumerate(arms):
            r = rows[w][n]
            v = [r["insert"], r["delete"]]
            ax.bar(x + (i - (len(arms) - 1) / 2) * wd, v, wd, color=c, label=n)
        s = 1e3 * search_ms(w)
        ax.axhline(s, ls="--", color="k", lw=1)
        ax.text(1.45, s * 1.15, f"one DiskANN search ({s / 1e3:.1f} ms)", ha="right", va="bottom", fontsize=8)
        ax.set_xticks(x, ["per inserted vector", "per deleted vector\n(DiskANN: mark + consolidation)"])
        ax.set_yscale("log")
        ax.set_ylim(0.5, 4 * max(1e3 * search_ms(w2) for w2, _ in WORKLOADS))
        ax.set_title(lab, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("cost per update (µs)")
    axes[1].legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.88))
    fig.tight_layout()
    fig.savefig(OUT / "update_cost.png", dpi=160)
    print("wrote", OUT / "update_cost.png")


if __name__ == "__main__":
    main()
