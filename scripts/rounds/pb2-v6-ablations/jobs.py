"""pb2-v6-ablations: the ablation arms of p10b-ablations on LAION under the final-v6 preset, with the oracle of p10d-oracle (best-recall
set per batch, damage budget off). The exact-backend arm keeps R = 100, max_ball_k = 50. Untimed, seed 0, 1%."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import laion_v6 as v6

RUN = "pb2-v6-ablations"
P10 = v6.load("p10-ablations")
ARMS = {name: extra for name, extra in P10.ABLATIONS.items() if name != "oracle"}
ARMS.update(P10.SHELL_CODES)
ARMS["oracle"] = P10.ABLATIONS["oracle"] + P10.ABLATIONS["nodebt"]
P10.arms = lambda cell: dict(ARMS)
cells = P10.cells
jobs = v6.converted_jobs(P10, RUN)


def expected(dataset, cell, budget):
    P10.RUN = RUN
    return P10.expected(dataset, cell, budget)
