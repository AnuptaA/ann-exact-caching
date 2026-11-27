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
          "--workload {w} {arms} --clients 16 --backend-procs 8 --n 1000000 --io-complete --k-deep {R} {extra} --out {out} > {log} 2>&1")


def exists(f):
    return Path(f).exists() and (Path(f).parent / "DONE").exists()


def final(ours_root, ours_sub="timed"):
    for w, b, R in CELLS:
        ours = f"{ours_root}/{w}/b{b:g}/{ours_sub}/ogreedy.json"
        arms = ["--arm none", f"--arm ours={ours}"]
        qv = [f for f in sorted(glob.glob(f"{RES}/qvcache_det/{w}/b{b:g}/runs/timed_*.json")) if not f.endswith(".perq.json")]
        if qv:
            arms.append(f"--arm qvcache_official={qv[0]}")
        for mode, name in (("aker", "aker"), ("prox", "proximity")):
            f = f"{RES}/final_aker/{w}/b{b:g}/{mode}_timed/aker.json"
            if exists(f):
                arms.append(f"--arm {name}={f}")
        out = f"{T}/replay_v2_{w}_b{b:g}.json"
        print(f"[ -f {ours} ] && [ ! -f {out} ] && " + REPLAY.format(w=w, arms=" ".join(arms), R=R, extra="", out=out,
                                                                     log=f"/tmp/mx/replay_v2_{w}_b{b:g}.log"))


def drift(root=f"{RES}/drift_v5_timed", variants=("none", "debt", "hold")):
    for w, st, R in DRIFT:
        d = f"{root}/{w}/{st}"
        arms = ["--arm none"] + [f"--arm ours_{v}={d}/{v}_s0/ogreedy.json" for v in variants
                                  if exists(f"{d}/{v}_s0/ogreedy.json")]
        for mode, name in (("aker", "aker"), ("prox", "prox")):
            f = f"{RES}/drift_base/{w}/{st}/{mode}_timed/aker.json"
            if exists(f):
                arms.append(f"--arm {name}={f}")
        qv = f"{RES}/drift_base/{w}/{st}/qvcache/runs/qv.json"
        if Path(qv).exists():
            arms.append(f"--arm qvcache={qv}")
        out = f"{d}/replay.json"
        print(f"[ ! -f {out} ] && " + REPLAY.format(w=w, arms=" ".join(arms), R=R, out=out, log=f"/tmp/mx/replay_drift_{w}.log",
                                                    extra=f"--stream-name {st} --per-batch 1000"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["final", "drift"])
    ap.add_argument("--ours-root", default=f"{RES}/final")
    ap.add_argument("--ours-sub", default="timed", help="e.g. timed_debt (results/final_agesplit/<w>/b<b>/timed_debt)")
    ap.add_argument("--drift-root", default=f"{RES}/drift_v5_timed", help="e.g. results/drift_v6_timed")
    ap.add_argument("--variants", nargs="+", default=["none", "debt", "hold"])
    a = ap.parse_args()
    final(a.ours_root, a.ours_sub) if a.group == "final" else drift(a.drift_root, a.variants)
