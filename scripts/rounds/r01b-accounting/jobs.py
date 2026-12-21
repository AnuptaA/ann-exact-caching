"""r01b-accounting: full streams (everything after the cold start), seeds 0 and 1, per decision cell: the v9 preset as the
reference and bytes accounting at data-graph M 8, 16 and 32 (pool float32; also native where it differs). Each bytes run uses
the search list tuned for its M and pool type in r01a-tune. Runs on the DiskANN labels."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r01b-accounting"
SEEDS = (0, 1)


def _tune_module():
    spec = importlib.util.spec_from_file_location("r01a_tune", Path(__file__).parent.parent / "r01a-tune" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TUNE = _tune_module()


def cells(dataset):
    return TUNE.CELLS[dataset]


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in SEEDS:
        def sets(name, extra, variant=None):
            run_dir = common.RUNS / RUN / dataset / f"{cell}_{name}_s{seed}"
            return common.base_sets(cell, budget, run_dir, None, threads, seed=seed, variant=variant) + extra

        out.append((f"{cell}_v9_s{seed}", sets("v9", [])))
        for name, m, pool in TUNE.variants(dataset):
            out.append((f"{cell}_{name}_s{seed}", sets(name, TUNE.accounting_sets(m, pool), name)))
    return out
