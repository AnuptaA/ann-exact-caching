"""u244-pin-ablation-d970629-laion: ablation runs of stored commit d970629 rerun with the new budgets (1 runs)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

DATASET = "laion"
JOBS = [
 [
  "rc-diffusiondb_b0.01_noshell_s0",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/rc-diffusiondb",
   "stream=trace",
   "budget=0.009790245",
   "R=250",
   "max_ball_k=200",
   "warmup=none",
   "out=@RUNS@/u244-pin-ablation-d970629-laion/laion/rc-diffusiondb_b0.01_noshell_s0",
   "core_threads=8",
   "seed=0",
   "backend_file=simulations/approximate_hits/results/backends/rc-diffusiondb-r250/diskann.npz",
   "backend_target=0.95",
   "core_ef1=256",
   "core_pq_dir=simulations/approximate_hits/results/backends/rc-diffusiondb/diskann",
   "no_shells=true"
  ]
 ]
]


def cells(dataset):
    return [("pinned", 0.0)] if dataset == DATASET else []


def jobs(dataset, cell, budget, threads):
    return [(name, [s.replace("@RUNS@", str(common.RUNS)) for s in sets]) for name, sets in JOBS]


def expected(dataset, cell, budget):
    return [f"{name}/ogreedy.json" for name, _ in JOBS]
