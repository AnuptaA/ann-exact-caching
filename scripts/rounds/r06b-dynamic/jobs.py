"""r06b-dynamic: the final preset on spacev 0.6 update and drift streams, seed 1 (r06-dynamic ran seed 0; the r03 update arms counted all shells).
Updates (shell inserts and deletes, gradual and burst, exact backend): delete rule and insert check.
Drift (multishift, DiskANN labels): refit none against after-stop."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r06b-dynamic"
SEED = 1
CELL = ("spacev-aker-0.6", 0.01)
UPDATE_ARMS = {
    "refill_center": [],
    "requery_center": ["delete_rule=requery"],
    "refill_linear": ["insert_check=linear"],
}
DRIFT_ARMS = {"refit_none": [], "refit_after_stop": ["refit=after-stop"]}


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VARIANT = _module("r04-deeplist").variant


def cells(dataset):
    return [CELL]


def jobs(dataset, cell, budget, threads):
    out = []
    for schedule in ("gradual", "burst"):
        for arm, extra in UPDATE_ARMS.items():
            name = f"{cell}_upd_{schedule}_{arm}_s{SEED}"
            sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=SEED,
                                    labels=False, variant=VARIANT(dataset))
            out.append((name, ["preset=final"] + sets + ["data_change=shell", f"schedule={schedule}"] + extra))
    for arm, extra in DRIFT_ARMS.items():
        name = f"{cell}_drift_{arm}_s{SEED}"
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=SEED,
                                variant=VARIANT(dataset))
        out.append((name, ["preset=final"] + sets + ["stream=multishift"] + extra))
    return out
