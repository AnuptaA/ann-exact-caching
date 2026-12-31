"""u248m-v14-untimed-batchdouble-medrag: seeds 1 and 2 of MedRAG 0.1% batch_double, v14 code, seed-0 budget"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import rerun_v14 as rv

RUN = "u248m-v14-untimed-batchdouble-medrag"
BASE = "medrag-ip-100k_batch_double_s0|p9zzm5-sensitivity-v13"
SEEDS = (1, 2)


def with_seed(seed):
    entry = copy.deepcopy(rv.SPEC[BASE])
    entry["job"] = entry["job"].replace("_s0", f"_s{seed}")
    entry["sets"] = [f"seed={seed}" if s == "seed=0" else s for s in entry["sets"]]
    entry["seed"] = seed
    return entry


ENTRIES = [with_seed(seed) for seed in SEEDS]
rv.export(globals(), RUN, ENTRIES, [])
_post = post  # noqa: F821


def post(ds, cell, budget, threads):
    steps = _post(ds, cell, budget, threads)
    items = " ".join(f"{e['job']}={e['new_budget']}" for e in ENTRIES if e["dir"] == ds)
    out = common.RUNS / RUN / ds / "overbudget.json"
    cmd = f"{common.PY} scripts/rounds/overbudget_check.py {RUN} {ds} {out} 0.001 {items}"
    return steps + [("overbudget_check", cmd, str(out), [])]
