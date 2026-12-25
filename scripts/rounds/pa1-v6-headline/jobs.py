"""pa1-v6-headline: p02-headline under the final-v6 preset (abstention restart, R and max_ball_k from the deep rule: LAION R = 250,
max_ball_k = 200, with the R = 250 labels of p73-r250-labels), LAION only. Three seeds at every budget. Untimed; ef1 is the p02 tuning."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import laion_v6 as v6

RUN = "pa1-v6-headline"
HEAD = v6.load("p02-headline")
HEAD.seeds = lambda cell, budget: HEAD.SEEDS
cells = HEAD.cells
jobs = v6.converted_jobs(HEAD, RUN)


def expected(dataset, cell, budget):
    HEAD.RUN = RUN
    return HEAD.expected(dataset, cell, budget)
