"""u237-pin-scaling-6b275ca-spacev: scaling runs of stored commit 6b275ca rerun with the new budgets (6 runs)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

DATASET = "spacev"
JOBS = [
 [
  "spacev-aker-0.6-n30000000_b0.1_s0",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/spacev-aker-0.6-n30000000",
   "stream=trace",
   "budget=0.097885377",
   "R=100",
   "max_ball_k=50",
   "warmup=none",
   "out=@RUNS@/u237-pin-scaling-6b275ca-spacev/spacev/spacev-aker-0.6-n30000000_b0.1_s0",
   "core_threads=8",
   "seed=0",
   "backend_file=simulations/approximate_hits/results/backends/spacev-aker-0.6-n30000000/diskann.npz",
   "backend_target=0.95",
   "core_ef1=16",
   "core_pq_dir=simulations/approximate_hits/results/backends/spacev-n30000000/diskann"
  ]
 ],
 [
  "spacev-aker-0.6-n30000000_b0.1_s1",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/spacev-aker-0.6-n30000000",
   "stream=trace",
   "budget=0.097885377",
   "R=100",
   "max_ball_k=50",
   "warmup=none",
   "out=@RUNS@/u237-pin-scaling-6b275ca-spacev/spacev/spacev-aker-0.6-n30000000_b0.1_s1",
   "core_threads=8",
   "seed=1",
   "backend_file=simulations/approximate_hits/results/backends/spacev-aker-0.6-n30000000/diskann.npz",
   "backend_target=0.95",
   "core_ef1=16",
   "core_pq_dir=simulations/approximate_hits/results/backends/spacev-n30000000/diskann"
  ]
 ],
 [
  "spacev-aker-0.6-n30000000_b0.1_s2",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/spacev-aker-0.6-n30000000",
   "stream=trace",
   "budget=0.097885377",
   "R=100",
   "max_ball_k=50",
   "warmup=none",
   "out=@RUNS@/u237-pin-scaling-6b275ca-spacev/spacev/spacev-aker-0.6-n30000000_b0.1_s2",
   "core_threads=8",
   "seed=2",
   "backend_file=simulations/approximate_hits/results/backends/spacev-aker-0.6-n30000000/diskann.npz",
   "backend_target=0.95",
   "core_ef1=16",
   "core_pq_dir=simulations/approximate_hits/results/backends/spacev-n30000000/diskann"
  ]
 ],
 [
  "spacev-aker-0.99-n30000000_b0.1_s0",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/spacev-aker-0.99-n30000000",
   "stream=trace",
   "budget=0.098576024",
   "R=64",
   "max_ball_k=50",
   "warmup=none",
   "out=@RUNS@/u237-pin-scaling-6b275ca-spacev/spacev/spacev-aker-0.99-n30000000_b0.1_s0",
   "core_threads=8",
   "seed=0",
   "backend_file=simulations/approximate_hits/results/backends/spacev-aker-0.99-n30000000/diskann.npz",
   "backend_target=0.95",
   "core_ef1=32",
   "core_pq_dir=simulations/approximate_hits/results/backends/spacev-n30000000/diskann"
  ]
 ],
 [
  "spacev-aker-0.99-n30000000_b0.1_s1",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/spacev-aker-0.99-n30000000",
   "stream=trace",
   "budget=0.098576024",
   "R=64",
   "max_ball_k=50",
   "warmup=none",
   "out=@RUNS@/u237-pin-scaling-6b275ca-spacev/spacev/spacev-aker-0.99-n30000000_b0.1_s1",
   "core_threads=8",
   "seed=1",
   "backend_file=simulations/approximate_hits/results/backends/spacev-aker-0.99-n30000000/diskann.npz",
   "backend_target=0.95",
   "core_ef1=32",
   "core_pq_dir=simulations/approximate_hits/results/backends/spacev-n30000000/diskann"
  ]
 ],
 [
  "spacev-aker-0.99-n30000000_b0.1_s2",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/spacev-aker-0.99-n30000000",
   "stream=trace",
   "budget=0.098576024",
   "R=64",
   "max_ball_k=50",
   "warmup=none",
   "out=@RUNS@/u237-pin-scaling-6b275ca-spacev/spacev/spacev-aker-0.99-n30000000_b0.1_s2",
   "core_threads=8",
   "seed=2",
   "backend_file=simulations/approximate_hits/results/backends/spacev-aker-0.99-n30000000/diskann.npz",
   "backend_target=0.95",
   "core_ef1=32",
   "core_pq_dir=simulations/approximate_hits/results/backends/spacev-n30000000/diskann"
  ]
 ]
]


def cells(dataset):
    return [("pinned", 0.0)] if dataset == DATASET else []


def jobs(dataset, cell, budget, threads):
    return [(name, [s.replace("@RUNS@", str(common.RUNS)) for s in sets]) for name, sets in JOBS]


def expected(dataset, cell, budget):
    return [f"{name}/ogreedy.json" for name, _ in JOBS]
