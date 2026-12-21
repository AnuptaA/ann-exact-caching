#!/usr/bin/env python3
"""Job lines for the population-decline diagnosis (11-27). In the smallest-cache cells of results/final the hit rate falls by about
half partway through a stationary stream (MedRAG 100K 0.01%: 0.40 -> 0.23 near query 62K; LAION 0.3%: 0.24 -> 0.10 near 85K;
TriviaQA 0.6 0.3%: 0.14 -> 0.07 near 50K) while the entry count drops by 2/3 and memory stays full. The oracle hit rate of the
cache on each new batch (realized_prev, out of sample) drops too, so maintenance makes the cache itself worse.
Older policies did not collapse in the same cells: final_patch (periodic patch, marginal values on both sides), final_exchange
(before split credit / audited-hit candidates), final_R128 (deep lists of 128, balls of at most 100 vectors).

Variants (one switch each, current core, untimed, exact backend):
  base      the final configuration (replicates the decline with the current core)
  freeze    --og-freeze-after = warm-up: the warm-up cache is never changed (calibration goes on). Tells whether maintenance
            is net harmful in steady state, and whether the stream itself is stationary for the cache.
  split     --og-split: half of the query ids feed population (candidates and scoring), the other half calibration
  kcal      --og-kcal: per entry size K, candidates' gains are discounted by how well gains on the earlier half of the window
            predicted gains on the later half
  credfull  --og-credit-mode full: an incumbent gets full credit for every served vector it holds (shared vectors are not split
            among holders; the default before 11-2x)
  marginal  --og-marginal --og-score-all: candidates and incumbents valued by the same measure (marginal oracle hits gained /
            lost per vector) on the same labeled queries (misses weight 1, audited hits 1 / audit rate)
  lamfreeze --freeze-lambda-at = warm-up: maintenance as in base, the hit threshold fixed at its warm-up value (is a threshold
            jump the trigger?)

  python3 simulations/approximate_hits/diag_pop_jobs.py 1 > /tmp/mx/diag_pop.txt      # round 1: base / freeze / split / kcal
  python3 simulations/approximate_hits/diag_pop_jobs.py 2 > /tmp/mx/diag_pop2.txt     # round 2: credfull / marginal / lamfreeze, seed 1
  python3 simulations/approximate_hits/diag_pop_jobs.py 3 > /tmp/mx/diag_pop3.txt     # round 3: whole headline, current core,
                                                                                      # split (default) vs full credit, seeds 0 / 1
"""
import sys
import json
import subprocess

RES = "simulations/approximate_hits/results"
CELLS = [("medrag-ip-100k", "b0.0001"), ("rc-diffusiondb", "b0.003"), ("triviaqa-ip-0.6", "b0.003")]
CELLS2 = [("medrag-ip-100k", "b0.0001"), ("medrag-ip-100k", "b0.0003"), ("rc-diffusiondb", "b0.003"), ("triviaqa-ip-0.6", "b0.003")]


def cmd(src, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets], [])
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()


def line(src, out, sets):
    c = cmd(src, sets + [f"out={out}"])
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def variants(warm):
    return {"base": [], "freeze": [f"og_freeze_after={warm}"], "split": ["og_split=True"], "kcal": ["og_kcal=True"],
            "credfull": ["og_credit_mode=full"], "marginal": ["og_marginal=True", "og_score_all=True"],
            "lamfreeze": [f"freeze_lambda_at={warm}"]}


def main():
    rnd = sys.argv[1] if len(sys.argv) > 1 else "1"
    lines = []
    if rnd == "3":
        # round 3: the whole headline with the current core, the current default (split credit) and full credit, seed 0 then 1;
        # the slowest cells first (TriviaQA Zipf 0.6 at 1-10% take 5-10 h)
        import glob
        cells = [(f.split("/")[-4], f.split("/")[-3]) for f in glob.glob(f"{RES}/final/*/b*/headline/ogreedy.json")]
        cells = [c for c in cells if c[0] != "medrag-ip"]
        slow = {("triviaqa-ip-0.6", "b0.03"): 0, ("triviaqa-ip-0.6", "b0.1"): 1, ("triviaqa-ip-0.6", "b0.01"): 2,
                ("triviaqa-ip-0.6", "b0.003"): 3, ("triviaqa-ip-0.99", "b0.03"): 4, ("rc-diffusiondb", "b0.003"): 5}
        cells.sort(key=lambda c: (slow.get(c, 99), c))
        for seed in (0, 1):
            for w, b in cells:
                src = f"{RES}/final/{w}/{b}/headline/ogreedy.json"
                for v, fl in (("final_credfull", ["og_credit_mode=full"]), ("final_split", []),
                              ("final_agesplit", ["og_credit_age=True"])):
                    lines.append(line(src, f"{RES}/{v}/{w}/{b}/headline_s{seed}", fl + [f"seed={seed}"]))
        print("\n".join(lines))
        return
    if rnd == "1":
        todo = [(c, v, 0) for c in CELLS for v in ("base", "freeze", "split", "kcal")]
    else:
        todo = [(c, v, 0) for c in CELLS2 for v in ("credfull", "marginal", "lamfreeze")]
        todo += [(c, v, 1) for c in CELLS2[:2] for v in ("base", "freeze", "credfull", "marginal")]
        todo += [(CELLS2[1], v, 0) for v in ("base", "freeze")]
        todo.sort(key=lambda x: CELLS2.index(x[0]))
    for (w, b), v, seed in todo:
        src = f"{RES}/final/{w}/{b}/headline/ogreedy.json"
        warm = json.load(open(src))["args"]["warmup"]
        fl = variants(warm)[v] + ([f"seed={seed}"] if seed else [])
        lines.append(line(src, f"{RES}/diag_pop/{w}/{b}/{v}_s{seed}", fl))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
