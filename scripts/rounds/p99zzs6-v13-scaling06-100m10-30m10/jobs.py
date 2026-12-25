"""p99zzs6-v13-scaling06-100m10-30m10: SPACEV Zipf 0.6 at cache 10% on the 30M and 100M prefixes, seeds 0-2, under final-v6 on v13
(as p99zzs5-v13-scaling06-small). The 100M cell has long sequential rebuilds (see p99zzs1c-rebuild-time). Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import v6rounds

RUN = "p99zzs6-v13-scaling06-100m10-30m10"
SEEDS = (0, 1, 2)


def keep(cell, budget):
    zipf, n = bs.scale_split(cell)
    return zipf == "0.6" and n in (30_000_000, 100_000_000) and budget == 0.1


def all_seeds(mod):
    mod.seeds_of = lambda cell: SEEDS


globals().update(v6rounds.derive("p51-scale-tuned", RUN, keep=keep, patch=all_seeds))
