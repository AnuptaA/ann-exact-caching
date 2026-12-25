"""p99zzs1d-v6-scaling099: ReCal on SPACEV Zipf 0.99 against database size (1M, 3M, 10M, 30M, 100M; cache 1% and 10%), seeds 0-2,
under final-v6 on v13 (core_seq_build; abstention restart on), exact backend R = 100, max_ball_k = 50, search list core_ef1 tuned per
prefix as p51-scale-tuned. Left out: 30M at 1% (p94a and p95d2 ran it on v13) and 100M at 10% (p99zzs1e). Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import v6rounds

RUN = "p99zzs1d-v6-scaling099"
SEEDS = (0, 1, 2)
SKIP = {(30_000_000, 0.01), (100_000_000, 0.1)}


def keep(cell, budget):
    zipf, n = bs.scale_split(cell)
    return zipf == "0.99" and (n, budget) not in SKIP


def all_seeds(mod):
    mod.seeds_of = lambda cell: SEEDS


globals().update(v6rounds.derive("p51-scale-tuned", RUN, keep=keep, patch=all_seeds))
