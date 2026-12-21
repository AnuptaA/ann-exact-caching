#!/usr/bin/env python3
"""Drift plots (doc 9aw): per workload / shifted stream, hit rate and served retention per batch (mean over seeds) for the variants of
drift_v3_jobs.py, dotted vertical lines at the shifts, the stationary 'oracle ours' plateau of each phase's mix as a horizontal line,
and a table (per phase: mean hit rate, batches with retention below 0.9, alarms).

  python3 simulations/approximate_hits/plot_drift_v3.py
"""
import json
import glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("simulations/approximate_hits/results")
OUT = RES / "drift_v3" / "plots"
GROUPS = {"patch every 1K": ["base1", "A_audit", "A_hold"], "patch every 20K": ["baseE", "B_audit", "B_hold"]}
COL = {"base1": "#555555", "baseE": "#555555", "A_audit": "#D55E00", "B_audit": "#D55E00", "A_hold": "#0072B2", "B_hold": "#0072B2"}
LAB = {"base1": "no alarm", "baseE": "no alarm", "A_audit": "alarm + audits", "B_audit": "alarm + audits", "A_hold": "alarm + zero risk",
       "B_hold": "alarm + zero risk"}
CELLS = [("spacev-aker-0.6", "multishift", "SPACEV Zipf 0.6, multishift"), ("spacev-aker-0.6", "shift", "SPACEV Zipf 0.6, shift"),
         ("triviaqa-ip-0.6", "shift", "TriviaQA Zipf 0.6, shift"), ("rc-diffusiondb", "shift", "LAION-Prompts, shift")]


def runs(w, stream, name):
    out = []
    for d in sorted(glob.glob(str(RES / "drift_v3" / w / stream / f"{name}_s*"))):
        if (Path(d) / "DONE").exists():
            out.append(json.loads((Path(d) / "ogreedy.json").read_text()))
    return out


def series(rs):
    t = np.array([b["t"] for b in rs[0]["log"]])
    hit = np.mean([[b["served"] / b["n"] for b in r["log"]] for r in rs], axis=0)
    srv = np.sum([[b["served"] for b in r["log"]] for r in rs], axis=0)
    ret = np.sum([[b["served_retention_sum"] for b in r["log"]] for r in rs], axis=0) / np.maximum(srv, 1)
    ret = np.where(srv > 20 * len(rs), ret, np.nan)
    return t, hit, ret


def plateau(w, ph):
    rs = runs(w, "oracle", "or" + ph)
    if not rs:
        return None
    t, hit, _ = series(rs)
    return float(hit[t > t.max() - 15000].mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["| cell | phase | " + " | ".join(f"{n}" for g in GROUPS.values() for n in g) + " | oracle |", "|---|---|" + "---|" * 7]
    for w, stream, title in CELLS:
        z = np.load(RES / "online" / w / "streams.npz")
        ph = z["phase_multishift"] if stream == "multishift" else (z["phase_shift"] if "phase_shift" in z.files else z["phase"])
        stream_ids = z[stream]
        starts = [int(np.flatnonzero(ph == p)[0]) for p in range(int(ph.max()) + 1)] + [len(ph)]
        orc = {"A": plateau(w, "A"), "B": plateau(w, "B")}
        fig, ax = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
        cell_stats = {}
        for gi, (gname, names) in enumerate(GROUPS.items()):
            for name in names:
                rs = runs(w, stream, name)
                if not rs:
                    continue
                t, hit, ret = series(rs)
                ax[0, gi].plot(t, 100 * hit, color=COL[name], ls="-" if "alarm" not in LAB[name] or "audits" in LAB[name] else "--", lw=1.4, label=LAB[name])
                ax[1, gi].plot(t, ret, color=COL[name], ls="-" if "audits" in LAB[name] or "no alarm" in LAB[name] else "--", lw=1.4, label=LAB[name])
                al = [e["t"] for r in rs for e in r["events"] if e["event"] == "alarm"]
                cell_stats[name] = (t, hit, ret, len(al) / len(rs))
            ax[0, gi].set_title(f"{title}: {gname}")
            ax[1, gi].axhline(0.9, color="red", lw=0.8, ls=":")
            for k in range(2):
                for s in starts[1:-1]:
                    ax[k, gi].axvline(s, color="k", ls=":", lw=0.8)
            for p in range(len(starts) - 1):
                key = "A" if (stream == "multishift" and p in (0, 3)) or (stream == "shift" and p == 0) else (
                    "B" if (stream == "multishift" and p == 2) or (stream == "shift" and p == 1) else None)
                if key and orc[key] is not None:
                    ax[0, gi].hlines(100 * orc[key], starts[p], starts[p + 1], color="green", lw=2, label="oracle ours" if p == 0 else None)
            ax[0, gi].set_ylabel("hit rate (%)")
            ax[1, gi].set_ylabel("served retention (target 0.9)")
            ax[1, gi].set_xlabel("request")
            ax[0, gi].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"{w}_{stream}.png", dpi=110)
        plt.close(fig)
        for p in range(len(starts) - 1):
            key = "A" if (stream == "multishift" and p in (0, 3)) or (stream == "shift" and p == 0) else (
                "B" if (stream == "multishift" and p == 2) or (stream == "shift" and p == 1) else None)
            cells = []
            for g in GROUPS.values():
                for n in g:
                    if n not in cell_stats:
                        cells.append("--")
                        continue
                    t, hit, ret, na = cell_stats[n]
                    m = (t > starts[p] + 1000) & (t <= starts[p + 1])
                    bad = int(np.sum(ret[m] < 0.9))
                    cells.append(f"{100 * hit[m].mean():.1f} / {bad}" if m.any() else "--")
            rows.append(f"| {w} {stream} | {p} | " + " | ".join(cells) + f" | {100 * orc[key]:.1f} |" if key and orc[key] is not None else
                        f"| {w} {stream} | {p} | " + " | ".join(cells) + " | -- |")
    (OUT / "table.md").write_text("hit rate % / batches with retention < 0.9, per phase (first batch of a phase excluded)\n\n" + "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
