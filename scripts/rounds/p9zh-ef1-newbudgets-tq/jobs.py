"""p9zh-ef1-newbudgets-tq: p60-ef1-newbudgets for the TriviaQA cells of this instance (core_ef1 at 0.3% and 3%), on the timed
instance, so the timed v6 rounds find their tuning files here. Same jobs as p60; existing tuning files are kept."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import newbudgets

P60 = newbudgets.load("p60-ef1-newbudgets")
RUN = "p9zh-ef1-newbudgets-tq"
P60.E01.RUN = RUN
cells = P60.cells
jobs = P60.jobs
post = P60.post


def expected(dataset, cell, budget):
    return []
