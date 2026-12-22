"""e01-tune-budgets (not published until the plan says so): the tuned search list core_ef1 at every budget of the plan.

r01a-tune tuned the decision budget of each cell. p01e-latency and p02-headline need core_ef1 at every budget they run, so this
round adds the missing tuning_core/<cell>/b<budget>_<variant>.json for the final accounting variant (the one r04-deeplist names):
the cold-start state under bytes accounting at that budget, then tune_core.py on it. Existing files are kept, never recomputed.
Budgets: spacev and triviaqa 1%, 10%; laion 0.3, 1, 3, 10%; medrag 0.03, 0.1, 0.3%."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "e01-tune-budgets"
BUDGETS = {
    "spacev": (0.01, 0.1),
    "triviaqa": (0.01, 0.1),
    "rc-diffusiondb": (0.01, 0.003, 0.03, 0.1),
    "medrag-ip-100k": (0.001, 0.0003, 0.003),
}


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TUNE = load("r01a-tune")
DEEP = load("r04-deeplist")


def cells(dataset):
    """Every (cell, budget) of the dataset, the decision budget of each cell first."""
    return [(cell, b) for cell, _ in TUNE.CELLS[dataset] for b in BUDGETS[common.family(cell)]]


def final_variant(dataset):
    """(name, graph M, pool dtype) of the accounting variant the final runs use."""
    name = DEEP.variant(dataset)
    return next(v for v in TUNE.variants(dataset) if v[0] == name)


def tuned(dataset, cell, budget):
    return (common.REPO / common.tuning_file(cell, budget, final_variant(dataset)[0])).exists()


def jobs(dataset, cell, budget, threads):
    if tuned(dataset, cell, budget):
        return []
    name, m, pool = final_variant(dataset)
    job = f"state_{cell}_b{budget:g}_{name}"
    sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / job, TUNE.COLD_START_QUERIES, threads, design_ef1=True)
    sets += TUNE.accounting_sets(m, pool) + [f"save_state={common.state_file(cell, budget, name)}"]
    return [(job, sets)]


def post(dataset, cell, budget, threads):
    if tuned(dataset, cell, budget):
        return []
    name, m, _ = final_variant(dataset)
    tuning = common.tuning_file(cell, budget, name)
    cmd = (f"{common.PY} simulations/approximate_hits/tune_core.py --workload {cell} --budget {budget:g} --threads {threads} "
           f"--graph-m {m} --state {common.state_file(cell, budget, name)} --out {tuning}")
    return [(f"tune_{cell}_b{budget:g}_{name}", cmd, tuning, [tuning])]
