"""p17-scale-ours: ReCal on the final preset against database size (Phase 8, the reference design's Fig. 23): SPACEV Zipf 0.6 and 0.99, cache 1% and 10%
of each prefix (1M, 3M, 30M, 100M; the 10M point is the Phase 2 headline run), seed 0, exact backend (the reference design's exception: there is no
DiskANN index per prefix, so no DiskANN labels and no PQ shells; own 4-bit shell samples at f 0.85, as r08 arms with own codes).
Needs the preps of p16-scale-prep. Instance: the spacev instance, after its other phases (names sort after f07)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "p17-scale-ours"
SEEDS = (0,)
OWN_CODES = ["core_shell_code=sq", "f=0.85"]


def cells(dataset):
    return bs.scale_cells() if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in SEEDS:
        name = f"{cell}_b{budget:g}_s{seed}"
        run_dir = common.RUNS / RUN / dataset / name
        sets = common.base_sets(cell, budget, run_dir, None, threads, seed=seed, labels=False, design_ef1=True)
        out.append((name, ["preset=final"] + sets + OWN_CODES))
    return out


def expected(dataset, cell, budget):
    return [str(common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_s{s}" / "ogreedy.json") for s in SEEDS]
