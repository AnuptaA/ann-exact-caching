#!/usr/bin/env python3
"""Hit-rate screening jobs (exact backend, untimed) for candidate workloads (doc 9av), one shell line each:
ours (final config: continuous greedy, R 128, balls up to K 100, mini cache 2%), LRU (k 10 / 20), QVCache (12-setting
subset of the round-2 grid) and the real Aker (the tuned grid: Standard alpha_T x alpha_L, Proximity thresholds).
Results: results/realcand/<prep>/b<B>/{ogreedy,lru_k*,qvcache_*}.json and results/aker_real/<prep>/trace_b<B>/.

  python3 simulations/approximate_hits/realcand_jobs.py rc-diffusiondb rc-t2i ... > /tmp/mx/rc_jobs.txt
"""
import sys
import itertools
import subprocess

RES = "simulations/approximate_hits/results"
TEMPLATE = f"{RES}/ablation_dyn/tripclick-ip/b0.1/og_R128/ogreedy.json"
SIM = "PYTHONPATH=. .venv/bin/python -u simulations/approximate_hits/online_sim.py"
BUDGETS = [0.003, 0.01, 0.03, 0.1]


def ours(prep, b, out):
    sets = [f"prep={RES}/online/{prep}", "stream=trace", f"budget={b}", "R=128", "max_ball_k=100", "warmup=none",
            "mini_cache_share=0.02", f"out={out}"]
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", TEMPLATE] + sum([["--set", s] for s in sets], [])
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()


def main():
    lines = []
    for prep in sys.argv[1:]:
        for b in BUDGETS:
            out = f"{RES}/realcand/{prep}/b{b:g}"
            base = f"--prep {RES}/online/{prep} --stream trace --budget {b} --R 128 --seed 0 --out {out}"
            lines.append(f"mkdir -p {out}/logs && [ -f {out}/ogreedy.json ] || {ours(prep, b, out)} "
                         f"> {out}/logs/ogreedy.txt 2>&1")
            for K in (10, 20):
                lines.append(f"mkdir -p {out}/logs && [ -f {out}/lru_k{K}_none.json ] || {SIM} {base} --method lru "
                             f"--k-lru {K} --detect --tag _k{K}_none > {out}/logs/lru_k{K}.txt 2>&1")
            for D, m in itertools.product([0.0, 0.025, 0.075, 0.15, 0.25, 0.5], [2, 8]):
                tag = f"D{D}_m{m}_r16x8"
                lines.append(f"mkdir -p {out}/logs && [ -f {out}/qvcache_{tag}.json ] || {SIM} {base} --method qvcache "
                             f"--qv-D {D} --qv-mini {m} --qv-dims 16 --qv-buckets 8 --tag _{tag} "
                             f"> {out}/logs/qvcache_{tag}.txt 2>&1")
        aker = subprocess.run(["python3", "simulations/approximate_hits/aker_real/aker_real_jobs.py", "--preps", prep,
                               "--budgets", *map(str, BUDGETS), "--tuned"], capture_output=True, text=True, check=True)
        # the Aker harness reads <prep>/top500.npy (only its first k + delta columns): a link to top128.npy
        lines += [l.replace("|| ", "|| PYTHONPATH=. ", 1) for l in aker.stdout.strip().splitlines()]
        # the authors' default setting too
        for b in BUDGETS:
            o = f"{RES}/aker_real/{prep}/trace_b{b:g}"
            lines.append(f"mkdir -p {o}/logs && [ -f {o}/at0.25_d0.json ] || PYTHONPATH=. .venv-ann/bin/python -u "
                         f"simulations/approximate_hits/aker_real/eval_aker_real.py --prep {RES}/online/{prep} "
                         f"--budget {b} --alpha-tighten 0.25 --delta 0 --stream trace --out {o}/at0.25_d0.json "
                         f"> {o}/logs/at0.25_d0.txt 2>&1")
    # ours first (the longest)
    lines.sort(key=lambda l: "ogreedy" not in l)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
