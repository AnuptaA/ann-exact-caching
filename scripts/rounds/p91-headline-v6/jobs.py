"""p91-headline-v6: p02-headline on the final-v6 preset (abstention restart on, R = 250 and max_ball_k = 200 on TriviaQA from the
rule), TriviaQA cells at 0.3, 1, 3 and 10%, seeds 0, 1 and 2 at every budget, full streams, untimed. core_ef1 is each cell's
existing tuning (p90-ef1-newbudgets-tq adds 0.3% and 3%)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import newbudgets
import v6

v6.apply()
P02 = newbudgets.load("p02-headline")
RUN = "p91-headline-v6"
P02.RUN = RUN
P02.seeds = lambda cell, budget: P02.SEEDS
BUDGETS = (0.01, 0.1, 0.03, 0.003)


def cells(dataset):
    """(cell, budget): the decision budget of each cell first (a dry run takes the first pair)."""
    return [(cell, b) for cell, _ in P02.decision_cells(dataset) for b in BUDGETS]


jobs = v6.preset_v6(P02.jobs)
expected = P02.expected
