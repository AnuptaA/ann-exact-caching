"""p62-aker-newbudgets: p03-aker (tune and select at T = 0.9, k = 10, then time Aker and Proximity+) at the 0.3% and 3% budgets of
the SPACEV and TriviaQA cells. No T or k variants (these are not decision cells)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import newbudgets

P03 = newbudgets.load("p03-aker")
RUN = "p62-aker-newbudgets"
P03.RUN = RUN
cells = newbudgets.cells
jobs = P03.jobs
post = P03.post
expected = P03.expected
