"""p13b-lance (SPACEV, MedRAG): p13-lance again under a new name. Both ran at d03df1a, before the fix that times the compose
latency every 50 requests (6c5563f); LAION's p13 has the fix. Same jobs and settings, results under this round's name."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RUN = "p13b-lance"


def _p13():
    spec = importlib.util.spec_from_file_location("p13_jobs", Path(__file__).parent.parent / "p13-lance" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUN = RUN
    return mod


P13 = _p13()


def cells(dataset):
    return P13.cells(dataset)


def jobs(dataset, cell, budget, threads):
    return P13.jobs(dataset, cell, budget, threads)


def post(dataset, cell, budget, threads):
    return P13.post(dataset, cell, budget, threads)


def expected(dataset, cell, budget):
    return P13.expected(dataset, cell, budget)
