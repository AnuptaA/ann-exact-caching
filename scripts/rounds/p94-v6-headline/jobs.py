"""p94-v6-headline: p02-headline under final-v6 on SPACEV Zipf 0.6 (R = 128, max_ball_k = 100): hit rate and recall, seeds 0-2 at 1% and 10%. Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds



def all_seeds(mod):
    mod.seeds = lambda cell, budget: mod.SEEDS


globals().update(v6rounds.derive("p02-headline", "p94-v6-headline", patch=all_seeds))
