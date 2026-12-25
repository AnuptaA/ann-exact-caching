"""p99zzsf-v13-sensitivity099: p20-sensitivity under final-v6 on SPACEV Zipf 0.99. Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

CELL = "spacev-aker-0.99"

globals().update(v6rounds.derive("p20-sensitivity", "p99zzsf-v13-sensitivity099", keep=lambda cell, budget: cell == CELL))
