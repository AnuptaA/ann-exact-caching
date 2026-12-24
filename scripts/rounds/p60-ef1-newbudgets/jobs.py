"""p60-ef1-newbudgets: the tuned search list core_ef1 at the 0.3% and 3% budgets of the SPACEV and TriviaQA cells, e01-style
(cold-start state under bytes accounting, then tune_core.py). Existing tuning files are kept."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import newbudgets

E01 = newbudgets.load("e01-tune-budgets")
RUN = "p60-ef1-newbudgets"
E01.RUN = RUN
cells = newbudgets.cells
jobs = E01.jobs
post = E01.post


def expected(dataset, cell, budget):
    return []
