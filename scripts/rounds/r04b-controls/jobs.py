"""r04b-controls: separates the list length R from the largest ball K'max in r04-deeplist's R = 50 arm (K'max 20, so shells held
ranks 21-50). Final preset, full streams, seed 0, DiskANN labels. Per cell: (a) R = 50 with K'max = 50, the capped rule's value
(empty shells), and (b) the cell's default R with K'max = 20 (a deep list, small balls)."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _module("r04-deeplist")
RUN = "r04b-controls"


def cells(dataset):
    return DEEP.cells(dataset)


def default_r(cell):
    return DEEP.LABEL_DEPTH[common.family(cell)]


def jobs(dataset, cell, budget, threads):
    arms = {"R50_K50": (50, 50), f"R{default_r(cell)}_K20": (default_r(cell), 20)}
    out = []
    for name, (r, k) in arms.items():
        run = f"{cell}_{name}_s0"
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / run, None, threads, seed=0,
                                variant=DEEP.variant(dataset))
        out.append((run, ["preset=final"] + sets + [f"R={r}", f"max_ball_k={k}"]))
    return out
