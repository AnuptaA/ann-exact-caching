"""r03-knobs: one option at a time against the r01/r02 choice (bytes accounting, native pool, data-graph M 16, intruder count over
all shells; the reference runs are r02-shells' "all" runs). Full streams, seeds 0 and 1, the search list tuned in r01a.
Static cells: model, min-neff, refit, calibration labels, exchange read cost. Update streams (spacev and triviaqa, shell
inserts and deletes, gradual and burst; exact backend): delete rules and the insert check, with the oracle path as jd's reference."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r03-knobs"
SEEDS = (0, 1)
GRAPH_M = 16
BASE = ["shell_scope=all"]
STATIC_ARMS = {
    "linear": ["model=linear"],
    "minneff100": ["min_neff=100"],
    "refit_after_stop": ["refit=after-stop"],
    "refit_every10": ["refit=every:10"],
    "maintained": ["cal_labels=maintained"],
    "readcost1": ["exchange_read_cost=1"],
}
UPDATE_STREAM = ["data_change=shell"]
SCHEDULES = ("gradual", "burst")
UPDATE_ARMS = {
    "oracle": [],
    "shrink": ["delete_rule=shrink"],
    "refill": ["delete_rule=refill"],
    "requery": ["delete_rule=requery"],
    "refill_center": ["delete_rule=refill", "insert_check=center-hnsw"],
}
UPDATE_CELLS = {"spacev": "spacev-aker-0.6", "triviaqa": "triviaqa-ip-0.6"}


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TUNE = _module("r01a-tune")
SHELLS = _module("r02-shells")


def cells(dataset):
    return TUNE.CELLS[dataset]


def run_sets(dataset, cell, budget, run_dir, threads, seed, extra, labels=True):
    sets = ["preset=v9"] + common.base_sets(cell, budget, run_dir, None, threads, seed=seed, labels=labels, variant=SHELLS.variant(dataset))
    return sets + TUNE.accounting_sets(GRAPH_M, SHELLS.pool(dataset)) + BASE + extra


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in SEEDS:
        for arm, extra in STATIC_ARMS.items():
            name = f"{cell}_{arm}_s{seed}"
            out.append((name, run_sets(dataset, cell, budget, common.RUNS / RUN / dataset / name, threads, seed, extra)))
        if UPDATE_CELLS.get(dataset) != cell:
            continue
        for schedule in SCHEDULES:
            for arm, extra in UPDATE_ARMS.items():
                name = f"{cell}_upd_{schedule}_{arm}_s{seed}"
                sets = run_sets(dataset, cell, budget, common.RUNS / RUN / dataset / name, threads, seed,
                                UPDATE_STREAM + [f"schedule={schedule}"] + extra, labels=False)
                out.append((name, sets))
    return out
