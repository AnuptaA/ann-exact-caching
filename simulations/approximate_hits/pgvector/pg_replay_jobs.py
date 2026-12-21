#!/usr/bin/env python3
"""Throughput replay lines with pgvector as the backend (11-28; throughput_replay.py --backend pgvector): SPACEV Zipf 0.6 / 0.99 at the
four cache sizes, the last 20,000 requests of each stream (the steady state, as the DiskANN replays' stage E), 16 clients, 8 pgvector
connections, arms none (pgvector alone), ours (pg_v7/<w>/b<b>/timed), QVCache (qvcache_det_pg/.../runs/timedf_*), Aker and Proximity+
(pg_aker/<w>/b<b>/{aker,prox}_timed). Run each line under quiet_tp.sh with pg_container.sh MODE=serve (CPUS=32-47); the replay itself
on cores 0-15. -> results/throughput/replay_pg_<w>_b<b>.json

  python3 simulations/approximate_hits/pgvector/pg_replay_jobs.py > /tmp/mx/replay_pg.txt
"""
import glob
from pathlib import Path

RES = "simulations/approximate_hits/results"
CELLS = [(w, b) for w in ("spacev-aker-0.99", "spacev-aker-0.6") for b in ("0.01", "0.1", "0.003", "0.03")]
ALL = ("spacev-aker-0.99", "spacev-aker-0.6", "triviaqa-ip-0.99", "triviaqa-ip-0.6", "rc-diffusiondb", "medrag-ip-100k")
BUDGETS = {"medrag-ip-100k": ("0.001", "0.003", "0.0003", "0.0001"), "triviaqa-ip-0.6": ("0.01", "0.1"), "triviaqa-ip-0.99": ("0.01", "0.1")}
K_DEEP = {"spacev-aker-0.99": 100, "spacev-aker-0.6": 100, "triviaqa-ip-0.99": 500, "triviaqa-ip-0.6": 500, "rc-diffusiondb": 128,
          "medrag-ip-100k": 128}     # ours' miss list (R), as final_replay_jobs.py
REPLAY = ("sh /tmp/mx/quiet_tp.sh taskset -c 0-15 env PYTHONPATH=. .venv-pg/bin/python simulations/approximate_hits/throughput_replay.py "
          "--workload {w} --backend pgvector {arms} --clients 16 --backend-procs 8 --n {n} --skip {skip} --io-complete --k-deep {kd} "
          "--pace-rereads{extra} --out {out} > {log} 2>&1")


def done(f):
    return Path(f).exists() and (Path(f).parent / "DONE").exists()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", nargs="+", default=None, help="all = every workload (four sizes each); default the SPACEV cells")
    ap.add_argument("--tag", default="pg", help="output: results/throughput/replay_<tag>_<w>_b<b>.json (pg_<deployment> from 11-28)")
    ap.add_argument("--v8", action="store_true", help="ours from pg_v8 (the v8 default) instead of pg_v7")
    ap.add_argument("--extra", default="", help="11-29: more throughput_replay.py flags (the host deployment: --pg-prewarm)")
    ap.add_argument("--n", type=int, default=20000, help="11-29: requests per arm (the last --n of the stream with --skip)")
    ap.add_argument("--skip", type=int, default=60000)
    a = ap.parse_args()
    if a.workloads:
        ws = ALL if a.workloads == ["all"] else a.workloads
        CELLS[:] = [(w, b) for w in ws for b in BUDGETS.get(w, ("0.01", "0.1", "0.003", "0.03"))]
    for w, b in CELLS:
        ours = f"{RES}/{'pg_v8' if a.v8 else 'pg_v7'}/{w}/b{b}/timed/ogreedy.json"
        arms = ["--arm none", f"--arm ours={ours}"]
        qv = [f for f in sorted(glob.glob(f"{RES}/qvcache_det_pg/{w}/b{b}/runs/timedf_*.json"))]
        if qv:
            arms.append(f"--arm qvcache_official={qv[0]}")
        for mode, name in (("aker", "aker"), ("prox", "proximity")):
            f = f"{RES}/pg_aker/{w}/b{b}/{mode}_timed/aker.json"
            if done(f):
                arms.append(f"--arm {name}={f}")
        out = f"{RES}/throughput/replay_{a.tag}_{w}_b{b}.json"
        print(f"[ -f {ours} ] && [ ! -f {out} ] && " + REPLAY.format(w=w, arms=" ".join(arms), out=out, kd=K_DEEP[w], n=a.n, skip=a.skip,
                                                                    extra=f" {a.extra}" if a.extra else "",
                                                                    log=f"/tmp/mx/replay_{a.tag}_{w}_b{b}.log"))


if __name__ == "__main__":
    main()
