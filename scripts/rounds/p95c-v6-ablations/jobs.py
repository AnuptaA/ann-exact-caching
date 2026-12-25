"""p95c-v6-ablations: p10-ablations under final-v6 on SPACEV Zipf 0.6. Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

globals().update(v6rounds.derive("p10-ablations", "p95c-v6-ablations"))
