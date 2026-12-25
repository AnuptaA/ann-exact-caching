"""p99zzse-v13-oracle099: p10d-oracle under final-v6 on SPACEV Zipf 0.99: the oracle without the debt budget. Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

CELL = "spacev-aker-0.99"

globals().update(v6rounds.derive("p10d-oracle", "p99zzse-v13-oracle099", keep=lambda cell, budget: cell == CELL))
