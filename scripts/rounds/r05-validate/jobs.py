"""r05-validate: the final preset on the six decision cells, full streams, seeds 0 and 1, DiskANN labels, accuracy only. Checked
against r01b-accounting's M16 runs (the reference): recall of hits >= T per cell, windows of 5,000 queries below T."""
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
RUN = "r05-validate"
SEEDS = (0, 1)


def cells(dataset):
    return DEEP.cells(dataset)


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in SEEDS:
        name = f"{cell}_final_s{seed}"
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                variant=DEEP.variant(dataset))
        out.append((name, ["preset=final"] + sets))
    return out
