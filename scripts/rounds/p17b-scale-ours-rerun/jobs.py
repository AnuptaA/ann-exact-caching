"""p17b-scale-ours-rerun: the two 10M, Zipf 0.99 cells of p17a-scale-ours, which failed because their prep (p17-scale-prep10m)
had not finished when p17a ran. Same jobs and settings, results under this round's name."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs

RUN = "p17b-scale-ours-rerun"


def _p17a():
    spec = importlib.util.spec_from_file_location("p17a_jobs", Path(__file__).parent.parent / "p17a-scale-ours" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUN = RUN
    return mod


P17A = _p17a()


def cells(dataset):
    return [(c, b) for c, b in P17A.cells(dataset) if c == "spacev-aker-0.99-n10000000"]


def jobs(dataset, cell, budget, threads):
    return P17A.jobs(dataset, cell, budget, threads)


def expected(dataset, cell, budget):
    return P17A.expected(dataset, cell, budget)
