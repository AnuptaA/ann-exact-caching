"""p99zzs4-v13-vark: p09-vark under final-v6 on v13 for SPACEV Zipf 0.99 (k = 1, 5, 100; the exact settings of p09-vark: R = 100 at
k = 1 and 5 is the rule's value for this cell, k = 100 keeps R = 500 on its own labels). Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

RUN = "p99zzs4-v13-vark"
globals().update(v6rounds.derive("p09-vark", RUN, keep=lambda cell, budget: cell == "spacev-aker-0.99"))
