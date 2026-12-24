"""The 0.3% and 3% budgets of the SPACEV and TriviaQA cells (item 6): shared by the p60-p65 rounds."""
import importlib.util
from pathlib import Path

ROUNDS = Path(__file__).parent
BUDGETS = (0.03, 0.003)
CELLS = {
    "spacev": ("spacev-aker-0.6", "spacev-aker-0.99"),
    "triviaqa": ("triviaqa-ip-0.6", "triviaqa-ip-0.99"),
}


def cells(dataset):
    """(cell, budget) pairs, 3% first (a dry run takes the first pair)."""
    return [(c, b) for b in BUDGETS for c in CELLS.get(dataset, ())]


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), ROUNDS / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
