#!/usr/bin/env python3
"""Throughput table of the candidate workloads (doc 9av) from results/throughput/replay_final_<w>_b<b>.json (closed loop,
16 clients, real DiskANN, I/O-complete): QPS of each arm, and ours / best alternative (Aker or QVCache) / DiskANN alone.

  python3 simulations/approximate_hits/rc_throughput_summary.py [rc-diffusiondb rc-nq]
"""
import sys
import json
from pathlib import Path

RES = Path("simulations/approximate_hits/results")
BUDGETS = {"rc-diffusiondb": (0.003, 0.01, 0.03), "rc-nq": (0.01, 0.03, 0.1)}


def main():
    for w in sys.argv[1:] or list(BUDGETS):
        print(f"\n{w}")
        print(f"{'size':>6} {'alone QPS':>9} | {'ours':>6} {'x':>5} {'hit':>5} | {'aker':>6} {'x':>5} {'hit':>5} | "
              f"{'qvcache':>7} {'x':>5} {'hit':>5} | ours / best alternative")
        for b in BUDGETS[w]:
            f = RES / "throughput" / f"replay_final_{w}_b{b:g}.json"
            if not f.exists():
                print(f"{100 * b:5.1f}%  (not run yet)")
                continue
            a = {x["arm"]: x for x in json.loads(f.read_text())}
            n0 = a["none"]["qps"]

            def c(k):
                x = a.get(k)
                return f"{x['qps']:6.1f} {x['qps'] / n0:5.2f} {100 * x['hit_rate']:5.1f}" if x else f"{'—':>6} {'':>5} {'':>5}"

            alts = [a[k]["qps"] for k in ("aker", "qvcache") if k in a]
            ratio = f"{a['ours']['qps'] / max(alts):.2f}x" if alts and "ours" in a else "—"
            print(f"{100 * b:5.1f}% {n0:9.1f} | {c('ours')} | {c('aker')} | {c('qvcache')} | {ratio}")
    print("\nx = QPS relative to DiskANN alone in the same run; hit = hit rate (%) of the replayed requests")


if __name__ == "__main__":
    main()
