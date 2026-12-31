"""u247-v14-untimed-seeds-triviaqa3: seeds 1 and 2 of TriviaQA T0.95 (0.6 and 0.99) and 0.6 batch_double at 1%, v14 code, seed-0 budgets"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import rerun_v14 as rv

RUN = "u247-v14-untimed-seeds-triviaqa3"
BASE = [
    'triviaqa-ip-0.6_T0.95_s0|p92-tsweep-v6',
    'triviaqa-ip-0.6_batch_double_s0|p95-sensitivity-v6',
    'triviaqa-ip-0.99_T0.95_s0|p92-tsweep-v6',
]
SEEDS = (1, 2)


def with_seed(key, seed):
    entry = copy.deepcopy(rv.SPEC[key])
    entry["job"] = entry["job"].replace("_s0", f"_s{seed}")
    entry["sets"] = [f"seed={seed}" if s == "seed=0" else s for s in entry["sets"]]
    entry["seed"] = seed
    return entry


ENTRIES = [with_seed(key, seed) for key in BASE for seed in SEEDS]
rv.export(globals(), RUN, ENTRIES, [])
_post = post  # noqa: F821


def post(ds, cell, budget, threads):
    steps = _post(ds, cell, budget, threads)
    items = " ".join(f"{e['job']}={e['new_budget']}" for e in ENTRIES if e["dir"] == ds)
    out = common.RUNS / RUN / ds / "overbudget.json"
    cmd = f"{common.PY} scripts/rounds/overbudget_check.py {RUN} {ds} {out} 0.01 {items}"
    return steps + [("overbudget_check", cmd, str(out), [])]
