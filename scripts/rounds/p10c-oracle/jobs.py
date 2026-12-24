"""p10c-oracle: the oracle ablation arm under its new definition (per batch, serve the queries with the highest true recall,
the largest set whose mean recall is >= T). Same cells, switches and seed as p10-ablations; p10 and p10b keep the old arm
(serve when a query's own recall >= T), superseded."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RUN = "p10c-oracle"


def _p10():
    spec = importlib.util.spec_from_file_location("p10_jobs", Path(__file__).parent.parent / "p10-ablations" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P10 = _p10()
ORACLE = {"oracle": P10.ABLATIONS["oracle"]}


def arms(cell):
    return dict(ORACLE)


P10.RUN, P10.arms = RUN, arms


def cells(dataset):
    return P10.cells(dataset)


def jobs(dataset, cell, budget, threads):
    return P10.jobs(dataset, cell, budget, threads)


def expected(dataset, cell, budget):
    return P10.expected(dataset, cell, budget)
