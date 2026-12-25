"""p95d-v6-oracle: p10d-oracle under final-v6 on SPACEV Zipf 0.6: the oracle without the debt budget. Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

globals().update(v6rounds.derive("p10d-oracle", "p95d-v6-oracle"))
