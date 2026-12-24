"""p61-headline-newbudgets: p02-headline (final preset, DiskANN labels, full streams) at the 0.3% and 3% budgets of the SPACEV
and TriviaQA cells, seed 0 as at the other non-decision budgets. Needs the tuning files of p60-ef1-newbudgets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import newbudgets

P02 = newbudgets.load("p02-headline")
RUN = "p61-headline-newbudgets"
P02.RUN = RUN
P02.seeds = lambda cell, budget: P02.SEEDS[:1]
cells = newbudgets.cells
jobs = P02.jobs
expected = P02.expected
