"""p9zx2-vark-k15-v6: k = 1 and 5 of p98zc-vark-v6 with R at k = 10 taken from the final-v6 rule (R = 128, max_ball_k = 100) instead
of the fixed 100; the k = 100 run of p98zc (R = 500) is unchanged and stays there. Same arms and tuned ef1; new round name, existing
results untouched. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6wrap

RUN = "p9zx2-vark-k15-v6"
_M = v6wrap.load("p09-vark", RUN)
_M.KS = (1, 5)


def _k_sets(k, cell):
    """p09 k_sets with R at k = 10 from the rule."""
    r10 = _M.common.deep_for(cell)[0]
    deep = max(r10, min(500, 5 * k))
    sizes = [m * k for m in _M.MENU if m * k <= 500]
    kmax = max(sizes) if deep >= 500 else max([s for s in sizes if s < deep] or [min(sizes)])
    return [f"k={k}", "ball_k_series=True", f"og_admit_all={2 * k}", f"R={deep}", f"max_ball_k={kmax}",
            f"core_ef2={max(2048, 2 * k)}"]


_M.k_sets = _k_sets
v6wrap.export(_M, globals())
