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
REPLAY = ("sh /tmp/mx/quiet_tp.sh taskset -c 0-15 env PYTHONPATH=. .venv-pg/bin/python simulations/approximate_hits/throughput_replay.py "
          "--workload {w} --backend pgvector {arms} --clients 16 --backend-procs 8 --n 20000 --skip 60000 --io-complete --k-deep 100 "
          "--pace-rereads --out {out} > {log} 2>&1")


def done(f):
    return Path(f).exists() and (Path(f).parent / "DONE").exists()


def main():
    for w, b in CELLS:
        ours = f"{RES}/pg_v7/{w}/b{b}/timed/ogreedy.json"
        arms = ["--arm none", f"--arm ours={ours}"]
        qv = [f for f in sorted(glob.glob(f"{RES}/qvcache_det_pg/{w}/b{b}/runs/timedf_*.json"))]
        if qv:
            arms.append(f"--arm qvcache_official={qv[0]}")
        for mode, name in (("aker", "aker"), ("prox", "proximity")):
            f = f"{RES}/pg_aker/{w}/b{b}/{mode}_timed/aker.json"
            if done(f):
                arms.append(f"--arm {name}={f}")
        out = f"{RES}/throughput/replay_pg_{w}_b{b}.json"
        print(f"[ -f {ours} ] && [ ! -f {out} ] && " + REPLAY.format(w=w, arms=" ".join(arms), out=out, log=f"/tmp/mx/replay_pg_{w}_b{b}.log"))


if __name__ == "__main__":
    main()
