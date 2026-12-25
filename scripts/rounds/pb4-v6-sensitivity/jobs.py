"""pb4-v6-sensitivity: p20-sensitivity on LAION under the final-v6 preset (five constants at 1/2x and 2x, seed 0, 1%). Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import laion_v6 as v6

RUN = "pb4-v6-sensitivity"
P20 = v6.load("p20-sensitivity")
cells = P20.cells
jobs = v6.converted_jobs(P20, RUN)


def expected(dataset, cell, budget):
    return P20.expected(dataset, cell, budget)
