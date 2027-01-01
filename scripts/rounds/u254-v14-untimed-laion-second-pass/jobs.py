"""u254-v14-untimed-laion-second-pass: rc-diffusiondb_centers_double_s0 of u217 rerun with the budget cut by its own complete state.

u217 ended 0.032% of M over. Budget = nominal - 1.05 x the run's own largest complete state (3,745,428 B) over M."""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import rerun_v14 as rv

RUN = "u254-v14-untimed-laion-second-pass"
NOMINAL = 0.01
BUDGET = "0.009800941"
JOB = "rc-diffusiondb_centers_double_s0"

ENTRY = copy.deepcopy(rv.SPEC[f"{JOB}|pb4-v6-sensitivity"])
ENTRY["new_budget"] = BUDGET
rv.export(globals(), RUN, [ENTRY], [])
_post = post  # noqa: F821


def post(ds, cell, budget, threads):
    steps = _post(ds, cell, budget, threads)
    if ds != ENTRY["dir"]:
        return steps
    out = common.RUNS / RUN / ds / "overbudget.json"
    cmd = f"{common.PY} scripts/rounds/overbudget_check.py {RUN} {ds} {out} {NOMINAL} {JOB}={BUDGET}"
    return steps + [("overbudget_check", cmd, str(out), [])]
