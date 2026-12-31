"""u242-pin-ablation-1d44fbc-laion: ablation runs of stored commit 1d44fbc rerun with the new budgets (1 runs)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

DATASET = "laion"
JOBS = [
 [
  "rc-diffusiondb_b0.01_exact_s0",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/rc-diffusiondb",
   "stream=trace",
   "budget=0.009806086",
   "R=250",
   "max_ball_k=200",
   "warmup=none",
   "out=@RUNS@/u242-pin-ablation-1d44fbc-laion/laion/rc-diffusiondb_b0.01_exact_s0",
   "core_threads=8",
   "seed=0",
   "core_ef1=256",
   "core_pq_dir=simulations/approximate_hits/results/backends/rc-diffusiondb/diskann"
  ]
 ]
]


def cells(dataset):
    return [("pinned", 0.0)] if dataset == DATASET else []


def jobs(dataset, cell, budget, threads):
    return [(name, [s.replace("@RUNS@", str(common.RUNS)) for s in sets]) for name, sets in JOBS]


def expected(dataset, cell, budget):
    return [f"{name}/ogreedy.json" for name, _ in JOBS]
