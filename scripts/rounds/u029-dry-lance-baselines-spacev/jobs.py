"""u029-dry-lance-baselines-spacev: dry run of the LanceDB baseline round (30,000 requests, floor 0.995, one batch of continuation, every selected setting timed); results under /data/runs/dry. See lance_baselines.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import lance_round

RUN = Path(__file__).parent.name
STOP_ON_FAILURE = False
cells = lance_round.cells
jobs = lance_round.jobs
expected = lance_round.expected


def post(dataset, cell, budget, threads):
    return lance_round.post(RUN, dataset, cell, budget, threads, preflight=False)
