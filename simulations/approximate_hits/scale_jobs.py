#!/usr/bin/env python3
"""Dataset scaling (11-28): ours at the v7 default (exact backend, own 4-bit shell samples, no audited-hit candidates) on the SPACEV
subsets of scale_prep.py (first 1M / 3M vectors; the 10M point is the headline run final_v7_noaudcand), same stream, cache 1% and 10%
of each database, seeds 0 and 1. -> results/scale_v7/<prep>-n<N>/b<b>/headline_s<seed>

  python3 simulations/approximate_hits/scale_jobs.py > /tmp/mx/scale_ours.txt
"""
import subprocess

RES = "simulations/approximate_hits/results"
WS = ("spacev-aker-0.99", "spacev-aker-0.6")
NS = (1000000, 3000000)
BS = ("b0.01", "b0.1")
V7 = ["og_credit_age=True", "debt_budget=60", "mini_cache_share=0", "og_cand_audits=False"]


def line(src, out, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets + [f"out={out}"]], [])
    c = subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


for seed in (0, 1):
    for n in NS:
        for w in WS:
            for b in BS:
                p = f"{w}-n{n}"
                print(line(f"{RES}/final/{w}/{b}/headline/ogreedy.json", f"{RES}/scale_v7/{p}/{b}/headline_s{seed}",
                           V7 + [f"prep={RES}/online/{p}", f"seed={seed}"]))
