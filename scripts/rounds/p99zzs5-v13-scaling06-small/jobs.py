"""p99zzs5-v13-scaling06-small: ReCal on SPACEV Zipf 0.6 against database size at 1M, 3M and 10M, cache 1% and 10%, seeds 0-2, under
final-v6 on v13 (exact backend R = 100, max_ball_k = 50, core_ef1 tuned per prefix as p51-scale-tuned). Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import v6rounds

RUN = "p99zzs5-v13-scaling06-small"
SEEDS = (0, 1, 2)


def keep(cell, budget):
    zipf, n = bs.scale_split(cell)
    return zipf == "0.6" and n in (1_000_000, 3_000_000, 10_000_000)


def all_seeds(mod):
    mod.seeds_of = lambda cell: SEEDS


globals().update(v6rounds.derive("p51-scale-tuned", RUN, keep=keep, patch=all_seeds))
