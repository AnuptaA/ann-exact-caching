"""p93-vark-v6: p09-vark on the final-v6 preset. R at k = 10 comes from the rule; the k-dependent R and max_ball_k otherwise
follow p09-vark, untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import newbudgets
import v6

v6.apply()
SRC = newbudgets.load("p09-vark")
RUN = "p93-vark-v6"
SRC.RUN = RUN


def k_sets(k, cell):
    r10 = common.deep_for(cell)[0]
    deep = max(r10, min(500, 5 * k))
    sizes = [m * k for m in SRC.MENU if m * k <= 500]
    kmax = max(sizes) if deep >= 500 else max([s for s in sizes if s < deep] or [min(sizes)])
    return [f"k={k}", "ball_k_series=True", f"og_admit_all={2 * k}", f"R={deep}", f"max_ball_k={kmax}",
            f"core_ef2={max(2048, 2 * k)}"]


SRC.k_sets = k_sets
cells = SRC.cells
jobs = v6.preset_v6(SRC.jobs)
expected = SRC.expected
