"""p99zzsa-v13-headline099: p02-headline under final-v6 on SPACEV Zipf 0.99 (R = 100, max_ball_k = 50): hit rate and recall, seeds 0-2 at 1% and 10%. Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

CELL = "spacev-aker-0.99"


def all_seeds(mod):
    mod.seeds = lambda cell, budget: mod.SEEDS


globals().update(v6rounds.derive("p02-headline", "p99zzsa-v13-headline099", keep=lambda cell, budget: cell == CELL, patch=all_seeds))
