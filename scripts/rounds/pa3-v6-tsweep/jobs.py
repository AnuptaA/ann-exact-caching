"""pa3-v6-tsweep: p07-tsweep on LAION under the final-v6 preset (T = 0.8, 0.85, 0.95, seed 0, 1%). Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import laion_v6 as v6

RUN = "pa3-v6-tsweep"
P07 = v6.load("p07-tsweep")
cells = P07.cells
jobs = v6.converted_jobs(P07, RUN)


def expected(dataset, cell, budget):
    return P07.expected(dataset, cell, budget)
