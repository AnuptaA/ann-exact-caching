"""p16e-drift-rerun (SPACEV): the QVCache drift run and the closed-loop replay of p12-drift, rerun on the current baselines.
p12-drift's replay ran before the timed Aker round (p16c) and the QVCache rerun (p16d); its DONE markers would make a rerun under
the same step names skip. The ReCal drift runs are reused from p12-drift (same code, same stream); the QVCache and replay steps
get a suffix and run here, with Aker and Proximity+ from the timed-Aker round."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RUN = "p16e-drift-rerun"


def _p12():
    spec = importlib.util.spec_from_file_location("p12_jobs", Path(__file__).parent.parent / "p12-drift" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.OURS_RUN, mod.RUN, mod.SUFFIX = "p12-drift", RUN, "_r2"
    return mod


P12 = _p12()


def cells(dataset):
    return P12.cells(dataset)


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    return P12.post(dataset, cell, budget, threads)


def expected(dataset, cell, budget):
    return P12.expected(dataset, cell, budget)
