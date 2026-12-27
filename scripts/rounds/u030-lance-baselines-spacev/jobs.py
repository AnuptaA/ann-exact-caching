"""u030-lance-baselines-spacev: Aker, Proximity+ and QVCache untimed in front of LanceDB (hits scored against LanceDB's answers), stored settings first, the DiskANN ranking after them when a cell misses the floor; selected settings that differ from the stored ones are timed. See lance_baselines.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import lance_round

RUN = Path(__file__).parent.name
STOP_ON_FAILURE = True
cells = lance_round.cells
jobs = lance_round.jobs
expected = lance_round.expected


def post(dataset, cell, budget, threads):
    return lance_round.post(RUN, dataset, cell, budget, threads, preflight=True)
