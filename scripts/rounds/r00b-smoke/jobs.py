"""r00b-smoke: the first 10,000 queries after the cold start, one cell per dataset, to check that every option runs on real data
and that costs and bytes are logged. Update streams (informed: inserts and deletes) on spacev and triviaqa only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r00b-smoke"
MAX_QUERIES = 30000        # cold start (at most 20,000 queries) + 10,000
FLOAT32_BASE = ("triviaqa", "medrag")
UPDATE_STREAM = ["data_change=shell", "schedule=gradual"]


def jobs(dataset, cell, budget, threads):
    def sets(name, extra):
        out = common.RUNS / RUN / dataset / name
        return ["preset=v9"] + common.base_sets(cell, budget, out, MAX_QUERIES, threads, labels=not name.startswith("upd_"), design_ef1=True) + extra

    plan = [("v9", []), ("bytes_f32", ["memory_accounting=bytes", "pool_dtype=float32"])]
    if dataset not in FLOAT32_BASE:       # native equals float32 there: the same run twice
        plan.append(("bytes_native", ["memory_accounting=bytes", "pool_dtype=native"]))
    if dataset in ("spacev", "triviaqa"):
        plan += [("upd_oracle", UPDATE_STREAM)]
        plan += [(f"upd_{rule}", UPDATE_STREAM + [f"delete_rule={rule}"]) for rule in ("shrink", "refill", "requery")]
        plan += [("upd_refill_center_hnsw", UPDATE_STREAM + ["delete_rule=refill", "insert_check=center-hnsw"])]
    return [(name, sets(name, extra)) for name, extra in plan]
