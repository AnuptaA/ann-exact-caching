#!/usr/bin/env python3
"""Speedup against the backend's latency (12-01, Jialin: where does a cache pay off?). For each cache, the timed run's measured
cache-path time per query (dt) and its hits give the mean latency in front of ANY backend whose search takes L: mean(dt) + miss rate x
L (a hit costs only its cache path; audits are background work, as in the timing figure). Speedup = L / that. As L grows it tends
to 1 / miss rate; below the break-even L = mean(dt) / hit rate the cache slows queries down. Markers: the mean measured latency of
the real backends we ran: DiskANN on SSD, pgvector with the index in memory, pgvector in the 16 GB container (Aker's setting) and
LanceDB on S3 (when measured; 12-02: replaces Amazon S3 Vectors). Hits come from the DiskANN-backed runs (labels against DiskANN's answers); another backend's
answers move hit rates a little (state this in the caption).

Runs: ours results/final_v9/<w>/<b>/timed (v9: automatic ef2), Aker / Proximity+ results/final_aker/<w>/<b>/{aker,prox}_timed,
QVCache results/qvcache_det/<w>/b<b>/runs/timedf_<final setting>.json.
  python3 simulations/approximate_hits/plot_backend_sweep.py   -> results/latest/backend_sweep.png, backend_sweep_table.md
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("simulations/approximate_hits/results")
COLS = [("SPACEV, Zipf 0.6", "spacev-aker-0.6", ("0.01", "0.1")), ("SPACEV, Zipf 0.99", "spacev-aker-0.99", ("0.01", "0.1")),
        ("LAION-Prompts", "rc-diffusiondb", ("0.01", "0.1")), ("TriviaQA, Zipf 0.6", "triviaqa-ip-0.6", ("0.01", "0.1")),
        ("TriviaQA, Zipf 0.99", "triviaqa-ip-0.99", ("0.01", "0.1")), ("MedRAG-Zipf 100K", "medrag-ip-100k", ("0.001", "0.003"))]
STYLE = {"ours": ("Ours", "#D55E00", "-", 2.2), "aker": ("Aker", "#0072B2", "-", 1.3), "prox": ("Proximity+", "#56B4E9", "--", 1.3),
         "qvcache": ("QVCache", "#009E73", "-", 1.3)}
L = np.logspace(0, 4, 200)                      # 1 ms ... 10 s


def run(f):
    f = Path(f)
    if not f.exists() or (f.name in ("ogreedy.json", "aker.json") and not (f.parent / "DONE").exists()):
        return None
    t = json.loads(f.read_text())["timing"]
    return np.asarray(t["dt_ms"], float), np.asarray(t["hit"], bool)


def qv(w, b):
    d = RES / "qvcache_det" / w / f"b{b}"
    try:
        tag = json.loads((d / "final.json").read_text())["setting"]
    except OSError:
        return None
    return run(d / "runs" / f"timedf_{tag}.json")


def backends(w):
    """mean single-query latency (ms) of every real backend we measured for this workload"""
    out = {}
    lat = RES / "timing_v6" / ("medrag-ip" if w == "medrag-ip-100k" else w) / "backend_s50_lat.npy"
    if lat.exists():
        out["DiskANN (SSD)"] = float(np.mean(np.load(lat))) * 1e3
    for name, root in (("pgvector, in memory", "timing_pg_host"), ("pgvector, 16 GB container", "timing_pg")):
        f = RES / root / w / "backend_s50.json"
        if f.exists():
            out[name] = float(json.loads(f.read_text())["limit10"]["mean_ms"])
    # 12-02: S3 Vectors was dropped (its recall cannot be tuned); LanceDB on S3 is the object-storage backend
    lat = RES / "timing_v6" / f"{w}-lance" / "backend_s50_lat.npy"
    if lat.exists():
        out["LanceDB on S3"] = float(np.mean(np.load(lat))) * 1e3
    return out


def main():
    fig, axes = plt.subplots(2, len(COLS), figsize=(3.4 * len(COLS), 6.6), sharex=True)
    rows = ["| cell | system | hit % | cache ms / query | break-even backend ms | speedup at 10 / 100 / 1,000 ms |", "|---|---|---|---|---|---|"]
    marks = {"DiskANN (SSD)": "o", "pgvector, in memory": "^", "pgvector, 16 GB container": "v", "LanceDB on S3": "*"}
    for j, (title, w, bs) in enumerate(COLS):
        be = backends(w)
        for i, b in enumerate(bs):
            ax = axes[i, j]
            runs = {"ours": run(RES / "final_v9" / w / f"b{b}" / "timed" / "ogreedy.json"),
                    "aker": run(RES / "final_aker" / w / f"b{b}" / "aker_timed" / "aker.json"),
                    "prox": run(RES / "final_aker" / w / f"b{b}" / "prox_timed" / "aker.json"), "qvcache": qv(w, b)}
            for name, r in runs.items():
                if r is None:
                    continue
                dt, hit = r
                miss = 1.0 - hit.mean()
                sp = L / (dt.mean() + miss * L)
                lab, col, ls, lw = STYLE[name]
                ax.plot(L, sp, color=col, ls=ls, lw=lw, label=lab)
                for bn, lv in be.items():
                    ax.plot([lv], [lv / (dt.mean() + miss * lv)], marks[bn], color=col, ms=6 if bn != "LanceDB on S3" else 9,
                            mec="k", mew=0.4)
                at = lambda x: x / (dt.mean() + miss * x)
                rows.append(f"| {w} {float(b) * 100:g}% | {lab} | {100 * hit.mean():.1f} | {dt.mean():.2f} | "
                            f"{dt.mean() / max(hit.mean(), 1e-9):.1f} | {at(10):.2f} / {at(100):.2f} / {at(1000):.2f} |")
            ax.axhline(1.0, color="0.5", lw=0.8)
            ax.set_xscale("log")
            ax.set_yscale("log")
            from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
            yt = [t for t in (0.1, 0.2, 0.5, 1, 1.5, 2, 3, 5, 10, 20, 50) if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
            ax.yaxis.set_major_locator(FixedLocator(yt))
            ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}x" for t in yt]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
            ax.xaxis.set_major_formatter(FixedFormatter(["1 ms", "10 ms", "100 ms", "1 s", "10 s"]))
            ax.grid(alpha=0.25, which="both")
            ax.set_title(f"{title}, {float(b) * 100:g}%", fontsize=9.5, loc="left", fontweight="bold")
            if i == 1:
                ax.set_xlabel("backend latency per query (ms)")
            if j == 0:
                ax.set_ylabel("speedup in mean latency")
    h, lab = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], marker=m, ls="", color="0.4", mec="k", mew=0.4, ms=7) for m in marks.values()]
    lab += [f"measured: {n}" for n in marks]
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Speedup against the backend's latency: measured cache-path time and hits, a miss costs the backend's latency", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    out = RES / "latest" / "backend_sweep.png"
    fig.savefig(out, dpi=130)
    (RES / "latest" / "backend_sweep_table.md").write_text("\n".join(rows) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
