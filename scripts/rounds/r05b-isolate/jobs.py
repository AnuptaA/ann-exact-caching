"""r05b-isolate: which of model / min-neff costs hit rate in the final preset (r05-validate was ~1 point below r01 on spacev 0.6)."""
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
RUN = "r05b-isolate"
SEEDS = (0, 1)
ARMS = {
    "logistic": ["model=logistic", "min_neff=0"],
    "linear": ["model=linear", "min_neff=0"],
    "neff100": ["model=logistic", "min_neff=100"],
}


def cells(dataset):
    return [c for c in DEEP.cells(dataset) if c[0] != "spacev-aker-0.99"]


def jobs(dataset, cell, budget, threads):
    out = []
    for arm, extra in ARMS.items():
        for seed in SEEDS:
            name = f"{cell}_{arm}_s{seed}"
            sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                    variant=DEEP.variant(dataset))
            out.append((name, ["preset=final"] + sets + extra))
    return out
