#!/usr/bin/env python3
"""Job lines for the throughput replays of the final policy against the official QVCache (deterministic build) and, where the earlier
timing runs picked one, Aker: arms none, ours (results/final/<w>/b<b>/timed), qvcache (results/qvcache_det/<w>/b<b>/runs/timed_*.json),
aker. Output: results/throughput/replay_det_<w>_b<b>.json. Run the lines one after the other (each pauses the other jobs, quiet_tp.sh).

  python3 simulations/approximate_hits/final_replay_jobs.py > /tmp/mx/final_replay.txt
"""
import glob
from pathlib import Path

RES = "simulations/approximate_hits/results"
T = f"{RES}/throughput"
CELLS = ([("spacev-aker-0.6", b, 100) for b in (0.01, 0.1)] + [("spacev-aker-0.99", b, 100) for b in (0.01, 0.1)] +
         [("triviaqa-ip-0.6", b, 500) for b in (0.01, 0.1)] + [("triviaqa-ip-0.99", b, 500) for b in (0.01, 0.1)] +
         [("medrag-ip", b, 128) for b in (0.0003, 0.001, 0.003)] + [("rc-diffusiondb", b, 128) for b in (0.003, 0.01, 0.03, 0.1)])
AKER = {("spacev-aker-0.6", 0.01): f"{T}/runs/spacev-aker-0.6/aker_prox0.1_d5_b0.01/aker.json",
        ("spacev-aker-0.6", 0.1): f"{T}/runs/spacev-aker-0.6/aker_prox0.2_d5_b0.1/aker.json",
        ("spacev-aker-0.99", 0.1): f"{T}/runs/spacev-aker-0.99/aker_prox0.2_d5_b0.1/aker.json",
        ("triviaqa-ip-0.6", 0.01): f"{T}/runs/triviaqa-ip-0.6/aker_prox0.03_d5_b0.01/aker.json",
        ("triviaqa-ip-0.6", 0.1): f"{T}/runs/triviaqa-ip-0.6/aker_prox0.05_d5_b0.1/aker.json",
        ("triviaqa-ip-0.99", 0.01): f"{T}/runs/triviaqa-ip-0.99/aker_prox0.05_d5_b0.01/aker.json"}


def main():
    for w, b, R in CELLS:
        ours = f"{RES}/final/{w}/b{b:g}/timed/ogreedy.json"
        qv = sorted(glob.glob(f"{RES}/qvcache_det/{w}/b{b:g}/runs/timed_*.json"))
        qv = [f for f in qv if not f.endswith(".perq.json")]
        arms = ["--arm none", f"--arm ours={ours}"]
        if qv:
            arms.append(f"--arm qvcache_official={qv[0]}")
        if (w, b) in AKER and Path(AKER[(w, b)]).exists():
            arms.append(f"--arm aker={AKER[(w, b)]}")
        out = f"{T}/replay_det_{w}_b{b:g}.json"
        print(f"[ -f {ours} ] && [ ! -f {out} ] && sh /tmp/mx/quiet_tp.sh env PYTHONPATH=. .venv-ann/bin/python "
              f"simulations/approximate_hits/throughput_replay.py --workload {w} {' '.join(arms)} --clients 16 --backend-procs 8 "
              f"--n 1000000 --io-complete --k-deep {R} --out {out} > /tmp/mx/replay_det_{w}_b{b:g}.log 2>&1")


if __name__ == "__main__":
    main()
