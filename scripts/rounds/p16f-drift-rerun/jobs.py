"""p16f-drift-rerun (SPACEV): p12-drift in full on the current code, under a new name. The ReCal drift runs of p12-drift ran at
d03df1a without log_served, so the replay charged no audits to ReCal; the QVCache and replay steps of p16e reused them. Here the
ReCal runs, the QVCache drift run and the replay all run again, with Aker and Proximity+ from the timed-Aker round."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RUN = "p16f-drift-rerun"


def _p12():
    spec = importlib.util.spec_from_file_location("p12_jobs", Path(__file__).parent.parent / "p12-drift" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUN = RUN
    return mod


P12 = _p12()


def cells(dataset):
    return P12.cells(dataset)


def jobs(dataset, cell, budget, threads):
    return P12.jobs(dataset, cell, budget, threads)


def post(dataset, cell, budget, threads):
    return P12.post(dataset, cell, budget, threads)


def expected(dataset, cell, budget):
    return P12.expected(dataset, cell, budget)
