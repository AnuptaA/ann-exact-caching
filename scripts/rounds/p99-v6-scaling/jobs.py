"""p99-v6-scaling: p51-scale-tuned under final-v6 (abstention restart on): SPACEV Zipf 0.6, 1%, 30M and 100M prefixes, seeds 0-2. The exact backend keeps R = 100, max_ball_k = 50. Untimed, hours long.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import v6rounds

def keep(cell, budget):
    zipf, n = bs.scale_split(cell)
    return zipf == "0.6" and n in (30_000_000, 100_000_000) and budget == 0.01


globals().update(v6rounds.derive("p51-scale-tuned", "p99-v6-scaling", keep=keep))
