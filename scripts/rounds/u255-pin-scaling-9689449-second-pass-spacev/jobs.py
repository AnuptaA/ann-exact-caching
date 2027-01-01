"""u255-pin-scaling-9689449-second-pass-spacev: spacev-aker-0.99-n100000000_b0.01_s2 of u237b rerun with the budget cut by its own complete state (1 run)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

DATASET = "spacev"
JOBS = [
 [
  "spacev-aker-0.99-n100000000_b0.01_s2",
  [
    "preset=final-v6",
    "prep=simulations/approximate_hits/results/online/spacev-aker-0.99-n100000000",
    "stream=trace",
    "budget=0.009760044",
    "R=200",
    "max_ball_k=100",
    "warmup=none",
    "out=@RUNS@/u255-pin-scaling-9689449-second-pass-spacev/spacev/spacev-aker-0.99-n100000000_b0.01_s2",
    "core_threads=8",
    "seed=2",
    "backend_file=simulations/approximate_hits/results/backends/spacev-aker-0.99-n100000000/diskann.npz",
    "backend_target=0.95",
    "core_ef1=32",
    "core_pq_dir=simulations/approximate_hits/results/backends/spacev-n100000000/diskann"
  ]
 ]
]


def cells(dataset):
    return [("pinned", 0.0)] if dataset == DATASET else []


def jobs(dataset, cell, budget, threads):
    return [(name, [s.replace("@RUNS@", str(common.RUNS)) for s in sets]) for name, sets in JOBS]


def expected(dataset, cell, budget):
    return [f"{name}/ogreedy.json" for name, _ in JOBS]
