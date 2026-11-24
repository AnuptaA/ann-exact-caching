#!/usr/bin/env python3
"""Untimed (exact-backend) runs that complete DiffusionDB's panel of the headline plot (doc 9av), the same line set the other
workloads have (plot_headline.py): ours final config (seeds 0, 1), ours (calibrated greedy) and continuous greedy
(seeds 0, 1), LRU (seed 1; seed 0 exists), QVCache with the paper's mini-index count (m = 4; the D procedure), real Aker
grids and paper default (exist). Results go where plot_headline looks: results/online/rc-diffusiondb/r2_trace[_b<B>]_s<seed>
and results/final/rc-diffusiondb/b<B>/headline[_s1].

  python3 simulations/approximate_hits/rc_plot_jobs.py > /tmp/mx/rc_p1.txt
"""
import subprocess

RES = "simulations/approximate_hits/results"
PREP = "rc-diffusiondb"
BUDGETS = [0.003, 0.01, 0.03, 0.1]
SIM = "PYTHONPATH=. .venv/bin/python -u simulations/approximate_hits/online_sim.py"


def r2(b, seed):
    suf = "" if b == 0.01 else f"_b{b:g}"
    return f"{RES}/online/{PREP}/r2_trace{suf}_s{seed}"


def line(out, name, flags, b, seed):
    return (f"mkdir -p {out}/logs && [ -f {out}/{name}.json ] || {SIM} --prep {RES}/online/{PREP} --stream trace --budget {b} --R 128 "
            f"--seed {seed} {flags} --out {out} > {out}/logs/{name}.txt 2>&1")


def main():
    out = []
    for b in BUDGETS:
        for seed in (0, 1):
            o = r2(b, seed)
            out.append(line(o, "greedy_none", "--method greedy --detect --tag _none", b, seed))
            out.append(line(o, "ogreedy_utility", "--method ogreedy --og-evict utility --detect --tag _utility", b, seed))
        o = r2(b, 1)
        for K in (10, 20):
            out.append(line(o, f"lru_k{K}_none", f"--method lru --k-lru {K} --detect --tag _k{K}_none", b, 1))
        o = r2(b, 0)
        for D in (0.0, 0.025, 0.075, 0.15, 0.25, 0.5):
            tag = f"D{D}_m4_r16x8"
            out.append(line(o, f"qvcache_{tag}", f"--method qvcache --qv-D {D} --qv-mini 4 --qv-dims 16 --qv-buckets 8 --tag _{tag}", b, 0))
    # ours, final config: the registry's headline lines (seed 0), and seed 1
    r = subprocess.run(["python3", "simulations/approximate_hits/final_jobs.py", "headline", PREP], capture_output=True, text=True, check=True)
    for l in r.stdout.splitlines():
        if not l.strip():
            continue
        out.append(l)
        out.append(l.replace("--seed 0", "--seed 1").replace("/headline", "/headline_s1"))
    print("\n".join(out))


if __name__ == "__main__":
    main()
