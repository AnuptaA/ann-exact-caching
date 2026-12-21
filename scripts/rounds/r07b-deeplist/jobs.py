"""r07b-deeplist: hit rate against the length R of the deep list asked of the backend on every miss, final preset (logistic model),
full streams, seed 1, DiskANN labels. R runs over 50, 100, 128, 200, 500 up to the cell's stored list depth. K'max follows
the reference design's rule: 50 below R = 128, 100 from 128, 500 from 500. Replaces r04-deeplist and r04b-controls, which ran with the linear model."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r07b-deeplist"


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _module("r04-deeplist")


def cells(dataset):
    return DEEP.cells(dataset)


def max_ball_k(r):
    return 500 if r >= 500 else 100 if r >= 128 else 50


def jobs(dataset, cell, budget, threads):
    out = []
    for r in DEEP.r_values(cell):
        name = f"{cell}_R{r}_s1"
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=1,
                                variant=DEEP.variant(dataset))
        out.append((name, ["preset=final"] + sets + [f"R={r}", f"max_ball_k={max_ball_k(r)}"]))
    return out
