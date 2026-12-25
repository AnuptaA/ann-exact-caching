"""p9zzm3-vark-v13: p09-vark under the final-v6 preset on the v13 core: k = 1, 5 and 100 with R at k = 10 from the rule (R = 128,
max_ball_k = 100; k = 100 keeps R = 500). Same cell, seed 0 and tuned ef1 (p98zc and p9zx2 together). New round name, existing
results untouched. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6wrap

RUN = "p9zzm3-vark-v13"
_M = v6wrap.load("p09-vark", RUN)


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
