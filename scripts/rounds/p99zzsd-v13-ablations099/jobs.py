"""p99zzsd-v13-ablations099: p10-ablations under final-v6 on SPACEV Zipf 0.99. Untimed. The bars of the paper's ablation figure plus the
4-bit shell codes arm."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

CELL = "spacev-aker-0.99"

globals().update(v6rounds.derive("p10-ablations", "p99zzsd-v13-ablations099", keep=lambda cell, budget: cell == CELL))
