"""p94c-v6-headline-v13: p94-v6-headline again on v13 (p94 was pinned before it): p02-headline under final-v6 on SPACEV Zipf 0.6, seeds 0-2 at 1% and 10%. Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds



def all_seeds(mod):
    mod.seeds = lambda cell, budget: mod.SEEDS


globals().update(v6rounds.derive("p02-headline", "p94c-v6-headline-v13", patch=all_seeds))
