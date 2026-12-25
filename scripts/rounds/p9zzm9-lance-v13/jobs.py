"""p9zzm9-lance-v13: p13b-lance (MedRAG) under the final-v6 preset on the v13 core. LanceDB keeps R = 100, max_ball_k = 50; the preset
adds the abstention restart. Same jobs, settings and timed seed-0 run as p13b-lance; results under this round's name. Has a timed
step: run it with no untimed work beside it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import v6wrap

RUN = "p9zzm9-lance-v13"
_M = v6wrap.load("p13b-lance", RUN)
_M.P13.RUN = RUN


def _base_sets(cell, budget, out, *args, deep=None, **kw):
    return v6wrap._BASE_SETS(cell, budget, out, *args, deep=common.EXACT_DEEP if deep is None else deep, **kw)


common.base_sets = _base_sets
v6wrap.export(_M, globals())
