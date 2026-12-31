"""u245-pin-ablation-d970629-triviaqa3: ablation runs of stored commit d970629 rerun with the new budgets (2 runs)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

DATASET = "triviaqa"
JOBS = [
 [
  "triviaqa-ip-0.6_b0.01_noshell_s0",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/triviaqa-ip-0.6",
   "stream=trace",
   "budget=0.009831386",
   "R=250",
   "max_ball_k=200",
   "warmup=none",
   "out=@RUNS@/u245-pin-ablation-d970629-triviaqa3/triviaqa/triviaqa-ip-0.6_b0.01_noshell_s0",
   "core_threads=8",
   "seed=0",
   "backend_file=simulations/approximate_hits/results/backends/triviaqa-ip-0.6/diskann.npz",
   "backend_target=0.95",
   "core_ef1=64",
   "core_pq_dir=simulations/approximate_hits/results/backends/index_study/aker_tqa/index",
   "no_shells=true"
  ]
 ],
 [
  "triviaqa-ip-0.99_b0.01_noshell_s0",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/triviaqa-ip-0.99",
   "stream=trace",
   "budget=0.009912471",
   "R=250",
   "max_ball_k=200",
   "warmup=none",
   "out=@RUNS@/u245-pin-ablation-d970629-triviaqa3/triviaqa/triviaqa-ip-0.99_b0.01_noshell_s0",
   "core_threads=8",
   "seed=0",
   "backend_file=simulations/approximate_hits/results/backends/triviaqa-ip-0.99/diskann.npz",
   "backend_target=0.95",
   "core_ef1=128",
   "core_pq_dir=simulations/approximate_hits/results/backends/index_study/aker_tqa/index",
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
