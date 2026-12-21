"""p07-tsweep (Phase 3): the target recall T = 0.8, 0.85, 0.95 on the six decision cells (1%; medrag 0.1%), final preset, seeds 0
and 1. T = 0.9 is p02-headline. DiskANN labels and the shell and model settings do not depend on T."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p07-tsweep"
TARGETS = (0.8, 0.85, 0.95)
SEEDS = (0, 1, 2)
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")


def _head():
    spec = importlib.util.spec_from_file_location("f02_headline", Path(__file__).parent.parent / "p02-headline" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HEAD = _head()
DEEP = HEAD.DEEP


def cells(dataset):
    return DEEP.cells(dataset)


def run_name(cell, target, seed):
    return f"{cell}_T{target:g}_s{seed}"


def jobs(dataset, cell, budget, threads):
    out = []
    for target in TARGETS:
        for seed in SEEDS:
            name = run_name(cell, target, seed)
            sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                    variant=DEEP.variant(dataset))
            out.append((name, ["preset=final"] + sets + [f"target={target:g}"]))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, t, s)}/{f}" for t in TARGETS for s in SEEDS for f in FILES]
