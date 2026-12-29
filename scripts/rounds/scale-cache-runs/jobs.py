"""scale-cache-runs: ReCal (final-v6) on the chosen scaling cells, DiskANN labels, first 40,000 requests, seeds 0, 1, 2.
Needs the preps of scale-cache-prep and the tuning of scale-cache-tune."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import scale_cache_common as sc

RUN = "scale-cache-runs"
DEEP = sc.load("r04-deeplist")
cells = sc.cells


def run_name(cell, budget, seed):
    return f"{cell}_b{budget:g}_s{seed}"


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in sc.SEEDS:
        name = run_name(cell, budget, seed)
        sets = common.v6_sets(cell, budget, common.RUNS / RUN / dataset / name, max_queries=common.SCALE_MAXQ,
                              threads=threads, seed=seed, variant=DEEP.variant(dataset))
        out.append((name, sets))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget, s)}/{f}" for s in sc.SEEDS for f in ("ogreedy.json", "DONE", "job.json", "log.txt")]
