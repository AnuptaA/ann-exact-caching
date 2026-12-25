"""p96-v6-newbudgets: p61-headline-newbudgets under final-v6 on SPACEV Zipf 0.6 (0.3% and 3%, seeds 0-2). Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds



def all_seeds(mod):
    mod.P02.seeds = lambda cell, budget: mod.P02.SEEDS


globals().update(v6rounds.derive("p61-headline-newbudgets", "p96-v6-newbudgets", patch=all_seeds))
