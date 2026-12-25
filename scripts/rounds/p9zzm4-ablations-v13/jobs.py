"""p9zzm4-ablations-v13: the ablation arms of p10-ablations under the final-v6 preset, all nine in one round (p10 and p10b split them),
with the corrected oracle arm of p10d-oracle (best-recall set per batch, damage budget off). Same cells, seed 0 and tuned ef1.
New round name, existing results untouched. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6wrap

RUN = "p9zzm4-ablations-v13"
_M = v6wrap.load("p10-ablations", RUN)
_ARMS = _M.arms


def arms(cell):
    out = _ARMS(cell)
    out["oracle"] = _M.ABLATIONS["oracle"] + _M.ABLATIONS["nodebt"]
    return out


_M.arms = arms
v6wrap.export(_M, globals())
