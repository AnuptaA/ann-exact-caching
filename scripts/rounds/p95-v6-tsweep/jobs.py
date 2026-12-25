"""p95-v6-tsweep: p07-tsweep under final-v6 on SPACEV Zipf 0.6. Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

globals().update(v6rounds.derive("p07-tsweep", "p95-v6-tsweep"))
