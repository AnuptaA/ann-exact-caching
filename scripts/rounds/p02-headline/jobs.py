"""p02-headline (Phase 2): hit rate and recall of hits of the final preset (PQ shells, 30 balls, R = 100, K'max 50, DiskANN
labels) at every budget of the plan, full streams; seeds 0, 1 and 2 at each cell's decision budget, seed 0 at the other budgets. Each run's log holds the charged bytes by component and the
working state; common.main writes working_state.json. Windows below T come from the logs (served_retention_sum, against the labels; the exact-ranking recall is reported separately).

Budgets: spacev and triviaqa 1% and 10%; laion 0.3, 1, 3, 10%; medrag 0.03, 0.1, 0.3%. The decision budget comes first (it is
the one dry runs use). The tuned search list core_ef1 is read per cell and budget (r01a-tune at the decision budget,
e01-tune-budgets at the others); a missing file stops the round."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p02-headline"
SEEDS = (0, 1, 2)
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


def seeds(cell, budget):
    """Three seeds for the headline comparison (the decision budget); one elsewhere."""
    return SEEDS if budget == BUDGETS[common.family(cell)][0] else SEEDS[:1]


def run_name(cell, budget, seed):
    return f"{cell}_b{budget:g}_s{seed}"


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in seeds(cell, budget):
        name = run_name(cell, budget, seed)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                variant=DEEP.variant(dataset))
        out.append((name, ["preset=final"] + sets))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget, s)}/{f}" for s in seeds(cell, budget) for f in FILES]
