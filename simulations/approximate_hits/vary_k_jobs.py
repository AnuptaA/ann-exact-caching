#!/usr/bin/env python3
"""Vary k (11-27, eval plan item 10; Jialin approved k = 1, 5, 10, 100 on three cells): ours at the v7 default (debt technique, no mini
cache, no audited-hit candidates, own 4-bit shell samples, exact backend) with every k-dependent setting scaled from its k = 10 value:
  ball sizes      k x (1, 2, 5, 10, 20, 50), at most 500 (--ball-k-scale; at k = 10 these are the default sizes)
  admission       misses are admitted as balls of 2k vectors (20 at k = 10)
  deep lists R    max(R at k = 10, min(500, 5k)): k = 100 needs room for a shell beyond its balls
  largest ball    the largest size below R (R >= 500: up to 500), the k = 10 rule (final_jobs.py: 50 for R 100, 100 for R 128)
  stage-2 search  at least 2k candidates
k = 10 is the headline run (final_v7_noaudcand). Cells: SPACEV Zipf 0.99 1%, TriviaQA Zipf 0.6 1%, MedRAG 100K 0.1%.
-> results/varyk_v7/k<k>/<w>/<b>/headline_s<seed>

  python3 simulations/approximate_hits/vary_k_jobs.py [--seeds 0 1] > /tmp/mx/varyk_ours.txt
"""
import json
import argparse
import subprocess

RES = "simulations/approximate_hits/results"
CELLS = [("triviaqa-ip-0.6", "b0.01"), ("medrag-ip-100k", "b0.001"), ("spacev-aker-0.99", "b0.01")]
KS = (100, 5, 1)
V7 = ["og_credit_age=True", "debt_budget=60", "mini_cache_share=0", "og_cand_audits=False"]


def settings(src_args, k, fixed=False, series=False):
    if fixed:
        # 11-28 variant: for k < 10 keep the k = 10 ball menu (10 ... 500) and admission (20): balls smaller than 10 cover too little
        # (k = 1 scaled: balls of 1-50 vectors, admitted at 2; hit rates came out below k = 5's)
        return [f"k={k}", f"og_admit_all={max(20, 2 * k)}", f"core_ef2={max(int(src_args.get('core_ef2') or 0), 2 * k)}"]
    R10 = int(src_args["R"])
    R = max(R10, min(500, 5 * k))
    # 11-28 series variant: the 1-2-5 series from k up to 500 (--ball-k-series), a superset of both the scaled menu (k ... 50 k) and the
    # k = 10 menu (10 ... 500); everything else as in the scaled variant
    mult = (1, 2, 5, 10, 20, 50, 100, 200, 500) if series else (1, 2, 5, 10, 20, 50)
    kvals = [m * k for m in mult if m * k <= 500]
    mbk = max(kvals) if R >= 500 else max([K for K in kvals if K < R] or [min(kvals)])
    ef2 = max(int(src_args.get("core_ef2") or 0), 2 * k)
    menu = ["ball_k_series=True"] if series else ["ball_k_scale=True"]
    return [f"k={k}"] + menu + [f"og_admit_all={2 * k}", f"R={R}", f"max_ball_k={mbk}", f"core_ef2={ef2}"]


def line(src, out, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets + [f"out={out}"]], [])
    c = subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--fixed-balls", action="store_true", help="k < 10 only: the k = 10 ball menu and admission -> varyk_v7_fixed")
    ap.add_argument("--series-balls", action="store_true", help="the 1-2-5 series from k to 500 as the ball menu -> varyk_v7_series")
    ap.add_argument("--v8", action="store_true", help="11-28: v8 settings (noise-scaled debt budget) with the series menu -> varyk_v8")
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS))
    a = ap.parse_args()
    for seed in a.seeds:
        for k in a.ks:
            for w, b in CELLS:
                src = f"{RES}/final/{w}/{b}/headline/ogreedy.json"
                sa = json.load(open(src))["args"]
                root = "varyk_v7_fixed" if a.fixed_balls else "varyk_v7_series" if a.series_balls else "varyk_v7"
                extra = []
                if a.v8:
                    root, extra = "varyk_v8", ["debt_auto=True", "debt_auto_rule=var", "debt_ref_sd=0.163"]
                print(line(src, f"{RES}/{root}/k{k}/{w}/{b}/headline_s{seed}",
                           V7 + settings(sa, k, a.fixed_balls, a.series_balls or a.v8) + extra + [f"seed={seed}"]))


if __name__ == "__main__":
    main()
