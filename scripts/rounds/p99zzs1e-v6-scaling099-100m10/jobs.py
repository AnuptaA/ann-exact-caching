"""p99zzs1e-v6-scaling099-100m10: the 100M prefix at cache 10% of p99zzs1d-v6-scaling099 (SPACEV Zipf 0.99, seeds 0-2, final-v6 on
v13). Separate because of its long sequential rebuilds (see p99zzs1c-rebuild-time). Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import v6rounds

RUN = "p99zzs1e-v6-scaling099-100m10"
SEEDS = (0, 1, 2)


def keep(cell, budget):
    zipf, n = bs.scale_split(cell)
    return zipf == "0.99" and n == 100_000_000 and budget == 0.1


def all_seeds(mod):
    mod.seeds_of = lambda cell: SEEDS


globals().update(v6rounds.derive("p51-scale-tuned", RUN, keep=keep, patch=all_seeds))
