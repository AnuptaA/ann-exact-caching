#!/usr/bin/env python3
"""Job lines for the closed-loop throughput replays (throughput_replay.py: 16 clients, 8 real DiskANN processes) of the timed runs.

  final   per cell: arms none, ours (<ours-root>/<w>/b<b>/timed/ogreedy.json), qvcache_official (results/qvcache_det/<w>/b<b>/runs/
          timed_*.json), aker and proximity (results/final_aker/<w>/b<b>/{aker,prox}_timed/aker.json, aker_timed_jobs.py final)
          -> results/throughput/replay_v2_<w>_b<b>.json
  drift   per drift stream, per batch of 1,000 queries (--per-batch 1000): arms none, ours_<variant> (results/drift_v5_timed/<w>/<stream>/
          <variant>_s0), aker / proximity (results/drift_base/<w>/<stream>/{aker,prox}_timed), qvcache (drift_base/.../qvcache/runs/qv.json)
          -> results/drift_v5_timed/<w>/<stream>/replay.json (plot_drift_grid.py reads it)
Each line runs under quiet_tp.sh (every other online_sim job is paused while the arms measure); run the lines one after the other.

  python3 simulations/approximate_hits/final_replay_jobs.py final [--ours-root results/final] > /tmp/mx/final_replay.txt
  python3 simulations/approximate_hits/final_replay_jobs.py drift > /tmp/mx/drift_replay.txt
"""
import sys
import glob
import argparse
from pathlib import Path

RES = "simulations/approximate_hits/results"
T = f"{RES}/throughput"
CELLS = ([("spacev-aker-0.6", b, 100) for b in (0.01, 0.1)] + [("spacev-aker-0.99", b, 100) for b in (0.01, 0.1)] +
         [("triviaqa-ip-0.6", b, 500) for b in (0.01, 0.1)] + [("triviaqa-ip-0.99", b, 500) for b in (0.01, 0.1)] +
         [("medrag-ip-100k", b, 128) for b in (0.0003, 0.001, 0.003)] +
         [("rc-diffusiondb", b, 128) for b in (0.003, 0.01, 0.03, 0.1)])
DRIFT = [("spacev-aker-0.6", "multishift", 100), ("triviaqa-ip-0.6", "shift", 500), ("rc-diffusiondb", "shift", 128),
         ("medrag-ip-100k", "shift", 128)]
REPLAY = ("sh /tmp/mx/quiet_tp.sh env PYTHONPATH=. .venv-ann/bin/python simulations/approximate_hits/throughput_replay.py "
          "--workload {w} {arms} --clients 16 --backend-procs 8 --n {n} --io-complete --k-deep {R} {extra} --out {out} > {log} 2>&1")
N = 1000000          # every recorded query after the warm-up (--n caps it; 11-27: --n 20000 for a quick first version)
TAG = "v2"
# 11-27: index folders whose ann_sample_data.bin keeps 5,000 points (make_tp_index_dirs.py): the node cache is built in minutes instead
# of about an hour per replay; same node count
B_ = "simulations/approximate_hits/results/backends"
TP_INDEX = {"spacev-aker-0.6": f"{B_}/spacev10m/diskann_tp5k", "spacev-aker-0.99": f"{B_}/spacev10m/diskann_tp5k",
            "triviaqa-ip-0.6": f"{B_}/index_study/aker_tqa/index_tp5k", "triviaqa-ip-0.99": f"{B_}/index_study/aker_tqa/index_tp5k",
            "medrag-ip-100k": f"{B_}/medrag-ip/diskann_tp5k", "rc-diffusiondb": f"{B_}/rc-diffusiondb/diskann_tp5k"}
USE_TP = False
QV_PREFIX, QV_DRIFT, EXTRA = "timed_", "qv.json", ""


def idx_opt(w):
    return f"--index-dir {TP_INDEX[w]}" if USE_TP and w in TP_INDEX else ""


def exists(f):
    return Path(f).exists() and (Path(f).parent / "DONE").exists()


def final(ours_root, ours_sub="timed", ours2_sub=None):
    for w, b, R in CELLS:
        ours = f"{ours_root}/{w}/b{b:g}/{ours_sub}/ogreedy.json"
        arms = ["--arm none", f"--arm ours={ours}"]
        if ours2_sub and exists(f"{ours_root}/{w}/b{b:g}/{ours2_sub}/ogreedy.json"):
            arms.append(f"--arm ours_{ours2_sub.replace('timed_', '')}={ours_root}/{w}/b{b:g}/{ours2_sub}/ogreedy.json")
        qv = [f for f in sorted(glob.glob(f"{RES}/qvcache_det/{w}/b{b:g}/runs/{QV_PREFIX}*.json")) if not f.endswith(".perq.json")]
        if qv:
            arms.append(f"--arm qvcache_official={qv[0]}")
        for mode, name in (("aker", "aker"), ("prox", "proximity")):
            f = f"{RES}/final_aker/{w}/b{b:g}/{mode}_timed/aker.json"
            if exists(f):
                arms.append(f"--arm {name}={f}")
        out = f"{T}/replay_{TAG}_{w}_b{b:g}.json"
        print(f"[ -f {ours} ] && [ ! -f {out} ] && " + REPLAY.format(w=w, arms=" ".join(arms), R=R, extra=(idx_opt(w) + " " + EXTRA).strip(), out=out, n=N,
                                                                     log=f"/tmp/mx/replay_{TAG}_{w}_b{b:g}.log"))


def drift(root=f"{RES}/drift_v5_timed", variants=("none", "debt", "hold")):
    for w, st, R in DRIFT:
        d = f"{root}/{w}/{st}"
        arms = ["--arm none"] + [f"--arm {'ours' if v == 'ours' else 'ours_' + v}={d}/{v}_s0/ogreedy.json" for v in variants
                                  if exists(f"{d}/{v}_s0/ogreedy.json")]
        for mode, name in (("aker", "aker"), ("prox", "prox")):
            f = f"{RES}/drift_base/{w}/{st}/{mode}_timed/aker.json"
            if exists(f):
                arms.append(f"--arm {name}={f}")
        qv = f"{RES}/drift_base/{w}/{st}/qvcache/runs/{QV_DRIFT}"
        if Path(qv).exists():
            arms.append(f"--arm qvcache={qv}")
        out = f"{d}/replay.json"
        print(f"[ ! -f {out} ] && " + REPLAY.format(w=w, arms=" ".join(arms), R=R, out=out, log=f"/tmp/mx/replay_drift_{w}.log",
                                                    extra=f"--stream-name {st} --per-batch 1000 {idx_opt(w)} {EXTRA}".strip(), n=N))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["final", "drift"])
    ap.add_argument("--ours-root", default=f"{RES}/final")
    ap.add_argument("--ours-sub", default="timed", help="e.g. timed_debt (results/final_agesplit/<w>/b<b>/timed_debt)")
    ap.add_argument("--ours2-sub", default=None, help="a second ours arm from the same root, e.g. timed_debt (arm ours_debt)")
    ap.add_argument("--drift-root", default=f"{RES}/drift_v5_timed", help="e.g. results/drift_v6_timed")
    ap.add_argument("--variants", nargs="+", default=["none", "debt", "hold"])
    ap.add_argument("--n", type=int, default=1000000, help="queries replayed per arm (11-27: 20000 for a quick first version)")
    ap.add_argument("--tag", default="v2", help="output name: results/throughput/replay_<tag>_<w>_b<b>.json")
    ap.add_argument("--tp-index", action="store_true", help="use the 5,000-point-sample index folders (fast node-cache build)")
    ap.add_argument("--qv-prefix", default="timed_", help="11-27: QVCache timed run file prefix in qvcache_det/<w>/b<b>/runs (timedf_: with "
                    "its per-request vector fetches, qv_fetch_runs.py)")
    ap.add_argument("--qv-drift", default="qv.json", help="QVCache drift run file (qvf.json: with its fetches)")
    ap.add_argument("--extra", default="", help="more throughput_replay.py options, e.g. --pace-rereads")
    a = ap.parse_args()
    N, TAG, USE_TP, QV_PREFIX, QV_DRIFT, EXTRA = a.n, a.tag, a.tp_index, a.qv_prefix, a.qv_drift, a.extra
    final(a.ours_root, a.ours_sub, a.ours2_sub) if a.group == "final" else drift(a.drift_root, a.variants)
