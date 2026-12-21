#!/usr/bin/env python3
"""One drift figure (results/latest/drift.png): columns = workloads, rows = hit rate, latency, throughput, served retention, all per
batch of 1,000 queries after the warm-up.

Lines
  ours           results/drift_v5_timed/<w>/<stream>/{none,debt,hold}_s0 (debt_jobs.py, seed 0, timed): per-batch recalibration only;
                 the debt technique (budget 60); the earlier zero-risk alarm (score alarm + hold)
  baselines      results/drift_base/<w>/<stream>/ (drift_baselines.py, aker_timed_jobs.py drift): Aker (adaptive thresholds) and
                 Proximity+ timed in our driver ({aker,prox}_timed; else the authors' harness, hit rate / retention only), the
                 official QVCache (qvcache/runs/qv.json + .perq.npz, cache-path ms per query), each at its stationary-tuned setting
  oracle ours    black: the same policy on a stationary stream of each phase's mix (drift_v5/<w>/oracle, else drift_v4)
  no cache       gray dotted (latency / throughput rows)
Latency per query = the cache path's measured time + for a miss the backend's mean measured DiskANN time (--timing-compose array);
throughput from the closed-loop replays (results/drift_v5_timed/<w>/<stream>/replay.json, per-batch QPS) once they exist.
Dotted vertical lines: the shifts.

  python3 simulations/approximate_hits/plot_drift_grid.py [--out FILE]
"""
import json
import glob
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("simulations/approximate_hits/results")
import os as _os
# 11-27: the current design's runs (age-aware credit): drift_v6_timed none / debt; DRIFT_ROOT=drift_v5_timed for the earlier ones
TIMED = RES / _os.environ.get("DRIFT_ROOT", "drift_v6_timed")
BASE = RES / "drift_base"
OURS = ([("none", "ours, recalibration only", "#7F7F7F", "-", 1.2), ("debt", "ours, debt technique", "#D55E00", "-", 2.0),
         ("hold", "ours, score alarm + hold", "#CC79A7", "--", 1.2)] if TIMED.name == "drift_v5_timed" else
        [("none", "ours, recalibration only", "#7F7F7F", "-", 1.2), ("debt", "ours + debt technique", "#D55E00", "-", 2.0)])
if TIMED.name.startswith("drift_v7"):            # 11-28: the v7 default (debt technique, PQ shells; runs named ours_s0)
    OURS = [("ours", "ours (v7 default: debt technique, PQ shells)", "#D55E00", "-", 2.0)]
if TIMED.name.startswith("drift_v8"):            # 11-29: the v8 default (noise-scaled debt budget, PQ shells; runs named ours_s0)
    OURS = [("ours", "ours (v8 default: noise-scaled debt budget, PQ shells)", "#D55E00", "-", 2.0)]
if TIMED.name.startswith("drift_v9"):            # 12-02: v9 (v8 + automatic serving search list; runs named ours_s0)
    OURS = [("ours", "ours", "#D55E00", "-", 2.0)]
BASELINES = [("aker", "Aker (adaptive thresholds)", "#0072B2", "-"), ("prox", "Proximity+", "#56B4E9", "-"),
             ("qvcache", "QVCache (official)", "#009E73", "-")]
CELLS = [("spacev-aker-0.6", "multishift", "SPACEV Zipf 0.6 (multishift)"), ("triviaqa-ip-0.6", "shift", "TriviaQA Zipf 0.6 (shift)"),
         ("rc-diffusiondb", "shift", "LAION-Prompts (shift)"), ("medrag-ip-100k", "shift", "MedRAG-Zipf, 100K (shift)")]
ROWS = ["hit rate (%)", "mean latency (ms)", "throughput (queries / s)", "served retention (target 0.9)"]


def load_json(f):
    f = Path(f)
    return json.loads(f.read_text()) if f.exists() and (f.parent / "DONE").exists() else None


def backend_ms(args):
    return float(np.mean(np.load(args["timing_compose"]))) * 1e3


def per_batch(r):
    """(t, hit rate, mean latency ms, served retention) per logged batch of an online_sim result"""
    log = r["log"]
    t = np.array([b["t"] for b in log])
    srv = np.array([b["served"] for b in log])
    hit = srv / np.array([b["n"] for b in log])
    ret = np.where(srv > 20, np.array([b["served_retention_sum"] for b in log]) / np.maximum(srv, 1), np.nan)
    nb = len(log)
    tm = r.get("timing")
    if not tm or "dt_ms" not in tm or not len(tm["dt_ms"]):
        return t, hit, np.full(nb, np.nan), ret
    lat = np.asarray(tm["dt_ms"], float) + np.where(np.asarray(tm["hit"], bool), 0.0, backend_ms(r["args"]))
    sizes = [b["n"] for b in log]
    if abs(len(lat) - sum(sizes)) > 1000:            # timed every --timing-every-th query: spread evenly
        idx = np.linspace(0, len(lat), nb + 1).astype(int)
        latb = np.array([lat[idx[i]:idx[i + 1]].mean() if idx[i + 1] > idx[i] else np.nan for i in range(nb)])
    else:
        edges = np.r_[0, np.cumsum(sizes)]
        latb = np.array([lat[edges[i]:edges[i + 1]].mean() if edges[i + 1] <= len(lat) else np.nan for i in range(nb)])
    return t, hit, latb, ret


def baseline(w, st, mode, back_ms):
    """per-batch series of a baseline, or None"""
    if mode in ("aker", "prox"):
        r = load_json(BASE / w / st / f"{mode}_timed" / "aker.json")
        if r is not None:
            return per_batch(r)
        f = BASE / w / st / f"{mode}.json"            # the authors' harness: hit rate and retention only
        if f.exists():
            log = json.loads(f.read_text())["log"]
            t = np.array([b["t"] for b in log])
            srv = np.array([b["served"] for b in log])
            # retention against the backend's answer (DiskANN), as ours; the harness's served_retention_sum is against the exact top-k
            rs = np.array([b.get("served_retention_backend_sum", b["served_retention_sum"]) for b in log])
            ret = np.where(srv > 20, rs / np.maximum(srv, 1), np.nan)
            return t, srv / np.array([b["n"] for b in log]), np.full(len(log), np.nan), ret
        return None
    d = BASE / w / st / "qvcache"
    if not (d / "runs" / "qv.json").exists():
        return None
    cell = json.loads((d / "cell.json").read_text())
    z = np.load(d / "runs" / "qv.perq.npz")
    hits, ret, ms = z["hits"], z["ret"], z["dt_ms"]
    w0, out = int(cell["warmup"]), []
    for s in range(w0, len(hits), 1000):
        h = hits[s:s + 1000]
        n_s = int(h.sum())
        lat = ms[s:s + 1000] + np.where(h, 0.0, back_ms)
        out.append((s + len(h), n_s / len(h), lat.mean(), ret[s:s + 1000][h].sum() / n_s if n_s > 20 else np.nan))
    t, hit, lat, rr = (np.array(x) for x in zip(*out))
    return t, hit, lat, rr


def oracle(w, ph):
    """the oracle run (stationary stream of the phase's mix, its own warm-up): (t, hit rate per batch), or None"""
    order = ("drift_v6", "drift_v5", "drift_v4") if TIMED.name != "drift_v5_timed" else ("drift_v5", "drift_v4")
    if TIMED.name.startswith(("drift_v7", "drift_v8", "drift_v9")):   # 11-28: the v7+ oracle runs use the drift runs' DiskANN answers
        order = (TIMED.name.replace("_timed", ""),)
    for top in order:
        rs = [json.loads((Path(d) / "ogreedy.json").read_text()) for d in sorted(glob.glob(str(RES / top / w / "oracle" / f"or{ph}_s*")))
              if (Path(d) / "DONE").exists()]
        if rs:
            hit = np.mean([[b["served"] / b["n"] for b in r["log"]] for r in rs], axis=0)
            t = np.array([b["t"] for b in rs[0]["log"]])
            return t, hit
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "latest" / "drift.png"))
    a = ap.parse_args()
    fig, ax = plt.subplots(4, len(CELLS), figsize=(5.6 * len(CELLS), 13), sharex="col", squeeze=False)
    for c, (w, st, title) in enumerate(CELLS):
        z = np.load(RES / "online" / w / "streams.npz")
        ph = z["phase_multishift"] if st == "multishift" else (z["phase_shift"] if "phase_shift" in z.files else z["phase"])
        starts = [int(np.flatnonzero(ph == p)[0]) for p in range(int(ph.max()) + 1)] + [len(ph)]
        rp = TIMED / w / st / "replay.json"
        replay = {x["arm"]: x for x in json.loads(rp.read_text())} if rp.exists() else {}
        back = None
        for v, lab, col, ls, lw in OURS:
            r = load_json(TIMED / w / st / f"{v}_s0" / "ogreedy.json")
            if r is None:
                continue
            back = back or backend_ms(r["args"])
            t, hit, lat, ret = per_batch(r)
            ax[0, c].plot(t, 100 * hit, color=col, ls=ls, lw=lw, label=lab)
            ax[1, c].plot(t, lat, color=col, ls=ls, lw=lw)
            ax[3, c].plot(t, ret, color=col, ls=ls, lw=lw)
            x = replay.get("ours" if v == "ours" else f"ours_{v}")
            if x and "batch_qps" in x:
                ax[2, c].plot(t[:len(x["batch_qps"])], x["batch_qps"], color=col, ls=ls, lw=lw)
        for mode, lab, col, ls in BASELINES:
            s = baseline(w, st, mode, back if back is not None else np.nan)
            if s is None:
                continue
            t, hit, lat, ret = s
            ax[0, c].plot(t, 100 * hit, color=col, ls=ls, lw=1.2, label=lab)
            ax[1, c].plot(t, lat, color=col, ls=ls, lw=1.2)
            ax[3, c].plot(t, ret, color=col, ls=ls, lw=1.0, alpha=0.8)
            x = replay.get(mode)
            if x and "batch_qps" in x:
                ax[2, c].plot(t[:len(x["batch_qps"])], x["batch_qps"], color=col, ls=ls, lw=1.2)
        if back is not None:
            ax[1, c].axhline(back, color="gray", ls=":", lw=1.3, label="no cache (DiskANN mean)")
            ax[1, c].legend(fontsize=7, loc="upper left")
        x = replay.get("none")
        if x and "batch_qps" in x:
            tt = np.arange(len(x["batch_qps"])) * 1000 + starts[0] + 21000
            ax[2, c].plot(tt, x["batch_qps"], color="gray", ls=":", lw=1.3, label="no cache")
        if not ax[2, c].lines:
            ax[2, c].text(0.5, 0.5, "closed-loop replays pending", transform=ax[2, c].transAxes, ha="center")
        for p in range(len(starts) - 1):
            key = "A" if (st == "multishift" and p in (0, 3)) or (st == "shift" and p == 0) else (
                "B" if (st == "multishift" and p == 2) or (st == "shift" and p == 1) else None)
            o = oracle(w, key) if key else None
            if o is not None:
                # 11-27: the oracle's own trajectory, aligned so that both have seen the same number of the phase's queries
                # (the oracle's first logged batch comes after its 20K-query warm-up on that mix)
                to, ho = o
                x = starts[p] + to
                m = x <= starts[p + 1]
                if m.any():
                    first = not any(l.get_label().startswith("oracle") for l in ax[0, c].lines)
                    ax[0, c].plot(x[m], 100 * ho[m], color="black", lw=1.6, ls="-",
                                  label="oracle ours (fresh cache on this phase's mix, same queries seen)" if first else None)
        for k in range(4):
            for s0 in starts[1:-1]:
                ax[k, c].axvline(s0, color="k", ls=":", lw=0.8)
            ax[k, c].grid(alpha=0.25, lw=0.5)
        ax[3, c].axhline(0.9, color="red", lw=0.8, ls=":")
        ax[3, c].set_ylim(0.6, 1.01)
        ax[0, c].set_title(title)
        ax[3, c].set_xlabel("query")
        if c == 0:
            for k in range(4):
                ax[k, c].set_ylabel(ROWS[k])
        ax[0, c].legend(fontsize=7)
    fig.suptitle("Workload drift: per batch of 1,000 queries (cache 1% of the dataset; MedRAG 0.1%). Baselines at their stationary-tuned "
                 "settings; latency = cache path + DiskANN's mean time on misses (loaded machine)", y=0.995, fontsize=10)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
