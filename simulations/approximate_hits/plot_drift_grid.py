#!/usr/bin/env python3
"""One drift figure (results/latest/drift.png): columns = workloads, rows = hit rate, latency, throughput, served retention, all per
batch of 1,000 requests, for the timed drift runs (results/drift_v4_timed, seed 0; drift_v3_jobs.py variants with the timing flags)
and their closed-loop replays in front of the real DiskANN backend (results/drift_v4_timed/<w>/<stream>/replay.json, per-batch QPS).
Dotted vertical lines: the shifts. Green: 'oracle ours' (stationary stream of the phase's mix, results/drift_v3/<w>/oracle).
Gray dotted (latency / throughput rows): no cache.

  python3 simulations/approximate_hits/plot_drift_grid.py
"""
import json
import glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("simulations/approximate_hits/results")
TIMED = RES / "drift_v4_timed"
VARIANTS = [("base1", "no alarm", "#555555", "-"), ("A_audit", "alarm + audits", "#D55E00", "-"), ("A_hold", "alarm + zero risk", "#0072B2", "--")]
CELLS = [("spacev-aker-0.6", "multishift", "SPACEV Zipf 0.6 (multishift)"), ("triviaqa-ip-0.6", "shift", "TriviaQA Zipf 0.6 (shift)"),
         ("rc-diffusiondb", "shift", "LAION-Prompts (shift)"), ("medrag-ip-100k", "shift", "MedRAG-Zipf, 100K (shift)")]
ROWS = ["hit rate (%)", "mean latency (ms)", "throughput (requests / s)", "served retention (target 0.9)"]


def load_run(w, st, v):
    """the timed run (seed 0); until it has finished, the untimed run of the same variant and seed (hit rate / retention only)"""
    for base in (TIMED,):
        d = base / w / st / f"{v}_s0"
        f = d / "ogreedy.json"
        if (d / "DONE").exists() and f.exists():
            return json.loads(f.read_text())
    return None


def per_batch(r):
    log = r["log"]
    t = np.array([b["t"] for b in log])
    hit = np.array([b["served"] / b["n"] for b in log])
    srv = np.array([b["served"] for b in log])
    ret = np.array([b["served_retention_sum"] for b in log]) / np.maximum(srv, 1)
    ret = np.where(srv > 20, ret, np.nan)
    nb = len(log)
    if "timing" not in r:
        return t, hit, np.full(nb, np.nan), ret
    # per-request latency = the cache path (dt_ms) + for a miss the backend's mean DiskANN time: the composed per-request array
    # (every 50th request of the trace) does not cover a drift stream, and timing-every-1 runs made before 11-26 hold NaN for it
    tm = r["timing"]
    back = float(np.mean(np.load(r["args"]["timing_compose"]))) * 1e3
    lat = np.asarray(tm["dt_ms"], float) + np.where(np.asarray(tm["hit"], bool), 0.0, back)
    bs = int(round(len(lat) / nb)) if nb else 1000
    bs = 1000 if abs(len(lat) - 1000 * nb) < 1000 else bs
    latb = np.array([lat[i * bs:(i + 1) * bs].mean() if len(lat[i * bs:(i + 1) * bs]) else np.nan for i in range(nb)])
    return t, hit, latb, ret


def oracle(w, ph):
    rs = [json.loads((Path(d) / "ogreedy.json").read_text()) for d in sorted(glob.glob(str(RES / "drift_v4" / w / "oracle" / f"or{ph}_s*")))
          if (Path(d) / "DONE").exists()]
    if not rs:
        return None
    hit = np.mean([[b["served"] / b["n"] for b in r["log"]] for r in rs], axis=0)
    t = np.array([b["t"] for b in rs[0]["log"]])
    return float(hit[t > t.max() - 15000].mean())


def main():
    fig, ax = plt.subplots(4, len(CELLS), figsize=(5.6 * len(CELLS), 12), sharex="col", squeeze=False)
    for c, (w, st, title) in enumerate(CELLS):
        z = np.load(RES / "online" / w / "streams.npz")
        ph = z["phase_multishift"] if st == "multishift" else (z["phase_shift"] if "phase_shift" in z.files else z["phase"])
        starts = [int(np.flatnonzero(ph == p)[0]) for p in range(int(ph.max()) + 1)] + [len(ph)]
        rp = TIMED / w / st / "replay.json"
        replay = {a["arm"]: a for a in json.loads(rp.read_text())} if rp.exists() else {}
        got = False
        for v, lab, col, ls in VARIANTS:
            r = load_run(w, st, v)
            if r is None:
                continue
            got = True
            t, hit, lat, ret = per_batch(r)
            ax[0, c].plot(t, 100 * hit, color=col, ls=ls, lw=1.3, label=lab)
            ax[1, c].plot(t, lat, color=col, ls=ls, lw=1.3)
            ax[3, c].plot(t, ret, color=col, ls=ls, lw=1.3)
            a = replay.get(f"ours_{v}")
            if a and "batch_qps" in a:
                ax[2, c].plot(t[:len(a["batch_qps"])], a["batch_qps"], color=col, ls=ls, lw=1.3)
        a = replay.get("none")
        if a and "batch_qps" in a:
            tt = np.arange(len(a["batch_qps"])) * 1000 + 21000
            ax[2, c].plot(tt, a["batch_qps"], color="gray", ls=":", lw=1.3, label="no cache")
            ax[1, c].plot(tt, a["batch_mean_ms"], color="gray", ls=":", lw=1.3)
        for k in (1, 2):
            if not ax[k, c].lines or all(len(l.get_xdata()) == 0 for l in ax[k, c].lines):
                ax[k, c].text(0.5, 0.5, "timed runs pending", transform=ax[k, c].transAxes, ha="center")
        for p in range(len(starts) - 1):
            key = "A" if (st == "multishift" and p in (0, 3)) or (st == "shift" and p == 0) else (
                "B" if (st == "multishift" and p == 2) or (st == "shift" and p == 1) else None)
            o = oracle(w, key) if key else None
            if o is not None:
                ax[0, c].hlines(100 * o, starts[p], starts[p + 1], color="green", lw=2, label="oracle ours" if p == 0 else None)
        for k in range(4):
            for s in starts[1:-1]:
                ax[k, c].axvline(s, color="k", ls=":", lw=0.8)
            ax[k, c].grid(alpha=0.25, lw=0.5)
        ax[3, c].axhline(0.9, color="red", lw=0.8, ls=":")
        ax[0, c].set_title(title)
        ax[3, c].set_xlabel("request")
        if c == 0:
            for k in range(4):
                ax[k, c].set_ylabel(ROWS[k])
        ax[0, c].legend(fontsize=8)
        if ax[2, c].get_legend_handles_labels()[0]:
            ax[2, c].legend(fontsize=8)
    fig.suptitle("Drift: ours with and without the shift alarm (cache 1% of the dataset), per batch of 1,000 requests", y=0.995)
    fig.tight_layout()
    out = RES / "latest" / "drift.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
