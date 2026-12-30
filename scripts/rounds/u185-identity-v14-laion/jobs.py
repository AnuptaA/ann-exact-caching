"""u185-identity-v14-laion: the pb1 LAION 3% seed 2 run again, to compare its output with the stored one. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import laion_v6 as v6

RUN = "u185-identity-v14-laion"
HEAD = v6.load("p02-headline")
HEAD.seeds = lambda cell, budget: (2,)
jobs = v6.converted_jobs(HEAD, RUN)


def cells(dataset):
    return [("rc-diffusiondb", 0.03)]


def expected(dataset, cell, budget):
    HEAD.RUN = RUN
    return HEAD.expected(dataset, cell, budget)
