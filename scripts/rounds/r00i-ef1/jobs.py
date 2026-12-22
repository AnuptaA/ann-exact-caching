"""r00i-ef1: the cold-start state of each decision cell, then tune_core.py on it (v9 preset): the deciding search list core_ef1
per cell. Later rounds read results/tuning_core/<cell>/b<budget>.json through common.base_sets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r00i-ef1"
CELLS = {
    "spacev": [("spacev-aker-0.6", 0.01), ("spacev-aker-0.99", 0.01)],
    "triviaqa": [("triviaqa-ip-0.6", 0.01), ("triviaqa-ip-0.99", 0.01)],
    "laion": [("rc-diffusiondb", 0.01)],
    "medrag": [("medrag-ip-100k", 0.001)],
}
COLD_START_QUERIES = 21000     # the cold start is at most 20,000 queries; the state is saved right after it


def cells(dataset):
    return CELLS[dataset]


def state_file(cell, budget):
    return f"{common.RES}/timing_v4/{cell}/state_b{budget:g}.npz"


def jobs(dataset, cell, budget, threads):
    if (common.REPO / common.tuning_file(cell, budget)).exists():
        return []
    out = common.RUNS / RUN / dataset / f"state_{cell}"
    sets = common.base_sets(cell, budget, out, COLD_START_QUERIES, threads, design_ef1=True) + [f"save_state={state_file(cell, budget)}"]
    return [(f"state_{cell}", sets)]


def post(dataset, cell, budget, threads):
    tuning = common.tuning_file(cell, budget)
    cmd = (f"{common.PY} simulations/approximate_hits/tune_core.py --workload {cell} --budget {budget:g} "
           f"--threads {threads}")
    return f"tune_{cell}", cmd, tuning, [tuning]
