"""u240-pin-updates-6fff2a6-triviaqa3: updates runs of stored commit 6fff2a6 rerun with the new budgets (4 runs)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

DATASET = "triviaqa"
JOBS = [
 [
  "triviaqa-ip-0.6_upd_burst_debt_s0",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/triviaqa-ip-0.6",
   "stream=trace",
   "budget=0.009846916",
   "R=250",
   "max_ball_k=200",
   "warmup=none",
   "out=@RUNS@/u240-pin-updates-6fff2a6-triviaqa3/triviaqa/triviaqa-ip-0.6_upd_burst_debt_s0",
   "core_threads=8",
   "seed=0",
   "core_ef1=64",
   "core_pq_dir=simulations/approximate_hits/results/backends/index_study/aker_tqa/index",
   "data_change=shell",
   "schedule=burst",
   "deliver_updates=request",
   "backend_stream_labels=simulations/approximate_hits/results/backends/triviaqa-upd250-burst"
  ]
 ],
 [
  "triviaqa-ip-0.6_upd_burst_debt_s1",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/triviaqa-ip-0.6",
   "stream=trace",
   "budget=0.009846916",
   "R=250",
   "max_ball_k=200",
   "warmup=none",
   "out=@RUNS@/u240-pin-updates-6fff2a6-triviaqa3/triviaqa/triviaqa-ip-0.6_upd_burst_debt_s1",
   "core_threads=8",
   "seed=1",
   "core_ef1=64",
   "core_pq_dir=simulations/approximate_hits/results/backends/index_study/aker_tqa/index",
   "data_change=shell",
   "schedule=burst",
   "deliver_updates=request",
   "backend_stream_labels=simulations/approximate_hits/results/backends/triviaqa-upd250-burst"
  ]
 ],
 [
  "triviaqa-ip-0.6_upd_burst_frozen_s0",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/triviaqa-ip-0.6",
   "stream=trace",
   "budget=0.009845884",
   "R=250",
   "max_ball_k=200",
   "warmup=none",
   "out=@RUNS@/u240-pin-updates-6fff2a6-triviaqa3/triviaqa/triviaqa-ip-0.6_upd_burst_frozen_s0",
   "core_threads=8",
   "seed=0",
   "core_ef1=64",
   "core_pq_dir=simulations/approximate_hits/results/backends/index_study/aker_tqa/index",
   "data_change=shell",
   "schedule=burst",
   "deliver_updates=request",
   "backend_stream_labels=simulations/approximate_hits/results/backends/triviaqa-upd250-burst",
   "debt_budget=0",
   "debt_auto=False",
   "freeze_lambda_at=40000"
  ]
 ],
 [
  "triviaqa-ip-0.6_upd_burst_frozen_s1",
  [
   "preset=final-v6",
   "prep=simulations/approximate_hits/results/online/triviaqa-ip-0.6",
   "stream=trace",
   "budget=0.009845884",
   "R=250",
   "max_ball_k=200",
   "warmup=none",
   "out=@RUNS@/u240-pin-updates-6fff2a6-triviaqa3/triviaqa/triviaqa-ip-0.6_upd_burst_frozen_s1",
   "core_threads=8",
   "seed=1",
   "core_ef1=64",
   "core_pq_dir=simulations/approximate_hits/results/backends/index_study/aker_tqa/index",
   "data_change=shell",
   "schedule=burst",
   "deliver_updates=request",
   "backend_stream_labels=simulations/approximate_hits/results/backends/triviaqa-upd250-burst",
   "debt_budget=0",
   "debt_auto=False",
   "freeze_lambda_at=40000"
  ]
 ]
]


def cells(dataset):
    return [("pinned", 0.0)] if dataset == DATASET else []


def jobs(dataset, cell, budget, threads):
    return [(name, [s.replace("@RUNS@", str(common.RUNS)) for s in sets]) for name, sets in JOBS]


def expected(dataset, cell, budget):
    return [f"{name}/ogreedy.json" for name, _ in JOBS]
