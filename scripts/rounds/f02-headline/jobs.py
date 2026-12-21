"""f02-headline (Phase 2): hit rate and recall of hits of the final preset (PQ shells, 30 balls, R = 100, K'max 50, DiskANN
labels) at every budget of the plan, full streams, seeds 0 and 1. Each run's log holds the charged bytes by component and the
working state; common.main writes working_state.json. Windows below T come from the logs (served_retention_sum, against the labels; the exact-ranking recall is reported separately).

Budgets: spacev and triviaqa 1% and 10%; laion 0.3, 1, 3, 10%; medrag 0.03, 0.1, 0.3%. The decision budget comes first (it is
the one dry runs use). The tuned search list core_ef1 exists only at the decision budget (r01a-tune); the other budgets use the
design value of common.EF1_DESIGN."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "f02-headline"
SEEDS = (0, 1)
BUDGETS = {
    "spacev": (0.01, 0.1),
    "triviaqa": (0.01, 0.1),
    "rc-diffusiondb": (0.01, 0.003, 0.03, 0.1),
    "medrag-ip-100k": (0.001, 0.0003, 0.003),
}
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = load("r04-deeplist")


def decision_cells(dataset):
    return DEEP.cells(dataset)


def cells(dataset):
    """Every (cell, budget) of the dataset, the decision budget of each cell first."""
    out = []
    for cell, _ in decision_cells(dataset):
        out += [(cell, b) for b in BUDGETS[common.family(cell)]]
    return out


def variant_for(dataset, cell, budget):
    """The accounting variant whose tuning file exists: only the decision budget is tuned."""
    tuned = (common.REPO / common.tuning_input(cell, budget, DEEP.variant(dataset))).exists()
    return DEEP.variant(dataset) if tuned else None


def run_name(cell, budget, seed):
    return f"{cell}_b{budget:g}_s{seed}"


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in SEEDS:
        name = run_name(cell, budget, seed)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                variant=variant_for(dataset, cell, budget))
        out.append((name, ["preset=final"] + sets))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget, s)}/{f}" for s in SEEDS for f in FILES]
