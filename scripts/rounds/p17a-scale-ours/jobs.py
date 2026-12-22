"""p17a-scale-ours: ReCal on the final preset against database size (Phase 8, the reference design's Fig. 23): SPACEV Zipf 0.6 and 0.99, cache 1% and 10%
of each prefix (1M, 3M, 30M, 100M) and of the 10M cell itself (so the line is consistent: the Phase 2 headline run uses DiskANN labels), seed 0, exact backend (the reference design's exception: there is no
DiskANN index per prefix, so no DiskANN labels and no PQ shells; own 4-bit shell samples at f 0.85, as r08 arms with own codes).
The search list core_ef1 of each prefix is the one tuned for the 10M cell of the same Zipf and cache share (p02-headline's file).
Needs the preps of p16-scale-prep. Instance: the spacev instance, after its other phases (names sort after f07)."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common


def _variant():
    spec = importlib.util.spec_from_file_location("r04_deeplist", Path(__file__).parent.parent / "r04-deeplist" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.variant


VARIANT = _variant()

RUN = "p17a-scale-ours"
SEEDS = (0,)
OWN_CODES = ["core_shell_code=sq", "f=0.85"]


def cells(dataset):
    if dataset != "spacev":
        return []
    full = [(f"spacev-aker-{z}", b) for z in bs.SCALE_Z for b in bs.SCALE_B]
    return bs.scale_cells() + full


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in SEEDS:
        name = f"{cell}_b{budget:g}_s{seed}"
        run_dir = common.RUNS / RUN / dataset / name
        sets = common.base_sets(cell, budget, run_dir, None, threads, seed=seed, labels=False, variant=VARIANT(dataset),
                                tuning_cell=bs.scale_parent(cell))
        out.append((name, ["preset=final"] + sets + OWN_CODES))
    return out


def expected(dataset, cell, budget):
    return [str(common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_s{s}" / "ogreedy.json") for s in SEEDS]
