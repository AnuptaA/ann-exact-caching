"""p9zzm7-drift-extra-v13: p21-drift-extra under the final-v6 preset (R and max_ball_k from the search-list rule, abstention restart on):
the extra drift streams (none, debt, hold) and the unservable shift, ReCal only. Same cell, seed 0 and tuned ef1. The stream prep
steps keep p21's markers, so a stream already in the cell's prep is not rebuilt. New round name, existing results untouched. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6wrap

RUN = "p9zzm7-drift-extra-v13"
OLD = "p21-drift-extra"
_M = v6wrap.load(OLD, RUN)
_POST = _M.post


def post(dataset, cell, budget, threads):
    steps = []
    for name, cmd, expect, rest in _POST(dataset, cell, budget, threads):
        if name.endswith("_prep"):
            cmd, expect = cmd.replace(f"/{RUN}/", f"/{OLD}/"), expect.replace(f"/{RUN}/", f"/{OLD}/")
        steps.append((name, cmd, expect, rest))
    return steps


_M.post = post
v6wrap.export(_M, globals())
