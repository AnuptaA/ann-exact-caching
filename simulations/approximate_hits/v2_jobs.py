#!/usr/bin/env python3
"""Job lines for the re-run of "ours" under the new continuous greedy (doc 9aw: Patch, fixed 20K window = --cal-span,
random candidate / scoring split 0.5), on the workloads of the paper plots (SPACEV Zipf, TriviaQA Zipf, MedRAG,
LAION-Prompts), plus the drift experiment.

  python3 simulations/approximate_hits/v2_jobs.py move        # print the moves of the old final-config results (exchange)
  python3 simulations/approximate_hits/v2_jobs.py headline    # untimed hit-rate runs, seeds 0 and 1
  python3 simulations/approximate_hits/v2_jobs.py drift       # shift / multishift streams: ours, static, LRU
  python3 simulations/approximate_hits/v2_jobs.py timed       # timed runs (quiet machine; run_jobs.py)
  python3 simulations/approximate_hits/v2_jobs.py replay      # throughput replays (sequential, quiet_tp.sh)
"""
import re
import subprocess
import sys
from pathlib import Path

RES = "simulations/approximate_hits/results"
T = f"{RES}/throughput"
FAMILIES = ("spacev-aker", "triviaqa-ip", "medrag-ip", "rc-diffusiondb")
# alternative arm of each throughput cell (the timing plot's pick, as in /tmp/mx/run_more.sh etc.): workload, size, arm, file, R
REPLAY = [("spacev-aker-0.6", 0.01, "aker", f"{T}/runs/spacev-aker-0.6/aker_prox0.1_d5_b0.01/aker.json", 100),
          ("spacev-aker-0.6", 0.1, "aker", f"{T}/runs/spacev-aker-0.6/aker_prox0.1_d5_b0.1/aker.json", 100),
          ("spacev-aker-0.99", 0.01, "qvcache", f"{T}/runs/spacev-aker-0.99/qvcache_D0.15_m8_r16x8_b0.01/qvcache.json", 100),
          ("spacev-aker-0.99", 0.1, "aker", f"{T}/runs/spacev-aker-0.99/aker_prox0.2_d5_b0.1/aker.json", 100),
          ("triviaqa-ip-0.6", 0.01, "aker", f"{T}/runs/triviaqa-ip-0.6/aker_prox0.03_d5_b0.01/aker.json", 500),
          ("triviaqa-ip-0.6", 0.1, "aker", f"{T}/runs/triviaqa-ip-0.6/aker_prox0.05_d5_b0.1/aker.json", 500),
          ("triviaqa-ip-0.99", 0.01, "aker", f"{T}/runs/triviaqa-ip-0.99/aker_prox0.05_d5_b0.01/aker.json", 500),
          ("triviaqa-ip-0.99", 0.1, "qvcache", f"{T}/runs/triviaqa-ip-0.99/qvcache_D0.25_m2_r16x8_b0.1/qvcache.json", 500),
          ("medrag-ip", 0.0003, "qvcache", f"{T}/runs/medrag-ip/qvcache_D0.0_m8_r16x8_b0.0003/qvcache.json", 128),
          ("medrag-ip", 0.001, "qvcache", f"{T}/runs/medrag-ip/qvcache_D0.15_m2_r16x8_b0.001/qvcache.json", 128),
          ("medrag-ip", 0.003, "qvcache", f"{T}/runs/medrag-ip/qvcache_D0.15_m2_r16x8_b0.003/qvcache.json", 128)]
DRIFT = [("spacev-aker-0.6", "shift"), ("spacev-aker-0.6", "multishift"), ("rc-diffusiondb", "shift")]


def final_lines(which):
    out = []
    for fam in FAMILIES:
        out += subprocess.run(["python3", "simulations/approximate_hits/final_jobs.py", which, fam], capture_output=True,
                              text=True, check=True).stdout.splitlines()
    return [l for l in out if l.strip()]


def seed1(l):
    return l.replace("/headline", "/headline_s1").replace("--seed 0 ", "--seed 1 ")


def main():
    which = sys.argv[1]
    if which == "move":
        for l in final_lines("headline") + final_lines("timed"):
            d = re.search(r"mkdir -p (\S+)", l).group(1)
            for x in (d, d.replace("/headline", "/headline_s1")) if d.endswith("/headline") else (d,):
                print(f"[ -d {x} ] && mkdir -p $(dirname {x.replace('/final/', '/final_exchange/')}) && "
                      f"mv {x} {x.replace('/final/', '/final_exchange/')}")
        print(f"mkdir -p {T}/old_exchange && for w in spacev-aker triviaqa-ip medrag-ip rc-diffusiondb; do "
              f"mv {T}/replay_final_$w*_b*.json {T}/old_exchange/ 2>/dev/null; done; "
              f"for f in {T}/old_exchange/replay_final_*_node_b*.json; do mv $f {T}/; done")
    elif which == "headline":
        h = final_lines("headline")
        for l in h:
            print(l)
        for l in h:
            print(seed1(l))
    elif which == "drift":
        for w, stream in DRIFT:
            base = next(l for l in final_lines("headline") if f"/final/{w}/b0.01/headline" in l)
            for seed in (0, 1):
                for name, extra in (("ours", ""), ("static", " --og-freeze-after 20000")):
                    d = f"{RES}/online/{w}/drift_v2/{stream}_b0.01_s{seed}/{name}"
                    l = base.replace(f"{RES}/final/{w}/b0.01/headline", d).replace("--stream trace", f"--stream {stream}")
                    l = l.replace("--seed 0 ", f"--seed {seed} ").replace(" --out ", f"{extra} --out ", 1)
                    print(l)
        # LRU on LAION-Prompts' shift stream (SPACEV's shift / multishift baselines exist in results/online/<w>/r2_*)
        src = f"{RES}/online/rc-diffusiondb/r2_trace_s0/lru_k20_none.json"
        for seed in (0, 1):
            d = f"{RES}/online/rc-diffusiondb/drift_v2/shift_b0.01_s{seed}/lru_k20"
            c = subprocess.run(["python3", "simulations/approximate_hits/rerun_cmd.py", src, "--set", "stream=shift",
                                "--set", f"seed={seed}", "--set", f"out={d}"], capture_output=True, text=True,
                               check=True).stdout.strip()
            print(f"mkdir -p {d} && [ -f {d}/DONE ] || {{ {c} > {d}/log.txt 2>&1 && touch {d}/DONE; }}")
    elif which == "timed":
        for l in final_lines("timed"):
            print(l)
    elif which == "replay":
        for w, b, arm, f, R in REPLAY:
            ours = f"{RES}/final/{w}/b{b:g}/timed"
            print(f"[ -f {ours}/DONE ] && [ ! -f {T}/replay_final_{w}_b{b:g}.json ] && sh /tmp/mx/quiet_tp.sh env PYTHONPATH=. "
                  f".venv-ann/bin/python simulations/approximate_hits/throughput_replay.py --workload {w} --arm none "
                  f"--arm ours={ours}/ogreedy.json --arm {arm}={f} --clients 16 --backend-procs 8 --n 1000000 --io-complete "
                  f"--k-deep {R} --out {T}/replay_final_{w}_b{b:g}.json > /tmp/mx/replay_v2_{w}_b{b:g}.log 2>&1")
        print(subprocess.run(["python3", "simulations/approximate_hits/rc_throughput_jobs.py", "--replay", "--only",
                              "rc-diffusiondb", "--tag", ""], capture_output=True, text=True, check=True).stdout.strip())


if __name__ == "__main__":
    main()
