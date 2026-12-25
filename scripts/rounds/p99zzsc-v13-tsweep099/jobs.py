"""p99zzsc-v13-tsweep099: p07-tsweep under final-v6 on SPACEV Zipf 0.99. Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

CELL = "spacev-aker-0.99"

globals().update(v6rounds.derive("p07-tsweep", "p99zzsc-v13-tsweep099", keep=lambda cell, budget: cell == CELL))
