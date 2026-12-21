#!/usr/bin/env python3
"""Dataset scaling (11-28): ours at the v7 default (exact backend, own 4-bit shell samples, no audited-hit candidates) on the SPACEV
subsets of scale_prep.py (first 1M / 3M vectors; the 10M point is the headline run final_v7_noaudcand), same stream, cache 1% and 10%
of each database, seeds 0 and 1. -> results/scale_v7/<prep>-n<N>/b<b>/headline_s<seed>
11-28: --ns 30000000 100000000 for the SPACEV1B prefixes of scale_big_prep.py.

  python3 simulations/approximate_hits/scale_jobs.py [--ns 1000000 3000000] > /tmp/mx/scale_ours.txt
"""
import argparse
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


ap = argparse.ArgumentParser()
ap.add_argument("--ns", type=int, nargs="+", default=list(NS))
ap.add_argument("--v8", action="store_true", help="11-28: v8 settings (noise-scaled debt budget) -> scale_v8")
A_ = ap.parse_args()
NS = A_.ns
ROOT, EXTRA = ("scale_v8", ["debt_auto=True", "debt_auto_rule=var", "debt_ref_sd=0.163"]) if A_.v8 else ("scale_v7", [])
for seed in (0, 1):
    for n in NS:
        for w in WS:
            for b in BS:
                p = f"{w}-n{n}"
                print(line(f"{RES}/final/{w}/{b}/headline/ogreedy.json", f"{RES}/{ROOT}/{p}/{b}/headline_s{seed}",
                           V7 + EXTRA + [f"prep={RES}/online/{p}", f"seed={seed}"]))
