"""p98zh-headline-seeds-v6: seeds 1 and 2 of p98za-headline-v6 at the budgets that run only seed 0 there (the user asked for
three seeds at every budget). Same arms and tuned ef1; new round name, existing results untouched. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6wrap

RUN = "p98zh-headline-seeds-v6"
_M = v6wrap.load("p02-headline", RUN)
_ALL_CELLS = _M.cells


def _is_decision(cell, budget):
    return budget == _M.BUDGETS[_M.common.family(cell)][0]


def _cells(dataset):
    return [(cell, b) for cell, b in _ALL_CELLS(dataset) if not _is_decision(cell, b)]


def _seeds(cell, budget):
    return _M.SEEDS[1:]


_M.cells = _cells
_M.seeds = _seeds
v6wrap.export(_M, globals())
