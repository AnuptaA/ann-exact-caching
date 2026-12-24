"""p64-qvcache-newbudgets: p04-qvcache (tune, refine, final and timed rerun at T = 0.9, k = 10) at the 0.3% and 3% budgets of the
SPACEV and TriviaQA cells, without the paper's untuned line. TriviaQA cells run on the peer instances (RECAL_S3_LABEL, RECAL_CELLS
and RECAL_STEPS=untimed, as p27) and are timed on the triviaqa instance by p65-tq-qv-timed.

A budget whose fixed bytes (PCA state, region records) leave no room for points is recorded by the cell step and the final stage as
infeasible_configs.json / infeasible.json: that is the result then (the cell does not fit)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import newbudgets

P04 = newbudgets.load("p04-qvcache")
RUN = "p64-qvcache-newbudgets"
P04.RUN = RUN
cells = newbudgets.cells
jobs = P04.jobs


def post(dataset, cell, budget, threads):
    return [s for s in P04.post(dataset, cell, budget, threads) if not s[0].endswith("_untuned")]


def expected(dataset, cell, budget):
    return [p for p in P04.expected(dataset, cell, budget) if not p.endswith("untuned.json")]
