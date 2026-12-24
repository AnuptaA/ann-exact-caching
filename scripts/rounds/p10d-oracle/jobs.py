"""p10d-oracle: the oracle ablation arm without the damage budget. p10c-oracle served the best-recall set of each batch (mean
recall >= T) but kept the damage budget, which stopped serving in 3 to 6 batches per run because the oracle sits exactly at T.
The oracle needs no estimate, so the budget is off here. Same cells and seed as p10-ablations; p10 and p10b (old oracle) and
p10c (budget on) are superseded."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RUN = "p10d-oracle"


def _p10():
    spec = importlib.util.spec_from_file_location("p10_jobs", Path(__file__).parent.parent / "p10-ablations" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P10 = _p10()
ORACLE = {"oracle": P10.ABLATIONS["oracle"] + P10.ABLATIONS["nodebt"]}


def arms(cell):
    return dict(ORACLE)


P10.RUN, P10.arms = RUN, arms


def cells(dataset):
    return P10.cells(dataset)


def jobs(dataset, cell, budget, threads):
    return P10.jobs(dataset, cell, budget, threads)


def expected(dataset, cell, budget):
    return P10.expected(dataset, cell, budget)
