"""p9zzm1-headline-v13: p02-headline under the final-v6 preset on the v13 core, three seeds at every budget (p98za and p9zx1 together).
Same cells, arms and tuned ef1 as p02-headline; new round name, existing results untouched. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6wrap

RUN = "p9zzm1-headline-v13"
_M = v6wrap.load("p02-headline", RUN)


def _seeds(cell, budget):
    return _M.SEEDS


_M.seeds = _seeds
v6wrap.export(_M, globals())
