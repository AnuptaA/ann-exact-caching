"""r05c-validate: the final preset (logistic model) on spacev 0.99, which r05b-isolate did not cover."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

spec = importlib.util.spec_from_file_location("r05_validate", Path(__file__).parent.parent / "r05-validate" / "jobs.py")
VAL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(VAL)
RUN = "r05c-validate"
VAL.RUN = RUN


def cells(dataset):
    return [c for c in VAL.cells(dataset) if c[0] == "spacev-aker-0.99"]


def jobs(dataset, cell, budget, threads):
    return [(name, sets) for name, sets in VAL.jobs(dataset, cell, budget, threads)]
