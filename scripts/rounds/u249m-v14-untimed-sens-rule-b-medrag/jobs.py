"""u249m-v14-untimed-sens-rule-b-medrag: eight MedRAG 0.1% sensitivity variants (rule B budgets) and TriviaQA 0.99 T0.95 seeds 0-2 at 1% (corrected budget), new output names, v14 code"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import rerun_v14 as rv

RUN = "u249m-v14-untimed-sens-rule-b-medrag"
BUDGETS = {
    'batch_half': '0.000957775',
    'centers_double': '0.000937745',
    'centers_half': '0.000937515',
    'freeball_double': '0.000937285',
    'freeball_half': '0.000937469',
    'scoreballs_double': '0.000937699',
    'scoreballs_half': '0.000937929',
    'window_half': '0.000942165',
}


def variant(name, budget):
    entry = copy.deepcopy(rv.SPEC[f"medrag-ip-100k_{name}_s0|p9zzm5-sensitivity-v13"])
    entry["job"] = entry["job"].replace("_s0", "_ruleb_s0")
    entry["new_budget"] = budget
    return entry


TQ_BUDGET = "0.009831040"


def tq_rerun(seed):
    entry = copy.deepcopy(rv.SPEC["triviaqa-ip-0.99_T0.95_s0|p92-tsweep-v6"])
    entry["job"] = entry["job"].replace("_s0", f"_ruleb_s{seed}")
    entry["sets"] = [f"seed={seed}" if s == "seed=0" else s for s in entry["sets"]]
    entry["seed"] = seed
    entry["new_budget"] = TQ_BUDGET
    return entry


NOMINAL = {"medrag": 0.001, "triviaqa": 0.01}
ENTRIES = [variant(name, budget) for name, budget in BUDGETS.items()] + [tq_rerun(seed) for seed in (0, 1, 2)]
rv.export(globals(), RUN, ENTRIES, [])
_post = post  # noqa: F821


def post(ds, cell, budget, threads):
    steps = _post(ds, cell, budget, threads)
    if not any(e["dir"] == ds for e in ENTRIES):
        return steps
    items = " ".join(f"{e['job']}={e['new_budget']}" for e in ENTRIES if e["dir"] == ds)
    out = common.RUNS / RUN / ds / "overbudget.json"
    cmd = f"{common.PY} scripts/rounds/overbudget_check.py {RUN} {ds} {out} {NOMINAL[ds]} {items}"
    return steps + [("overbudget_check", cmd, str(out), [])]
