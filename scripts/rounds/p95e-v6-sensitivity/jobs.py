"""p95e-v6-sensitivity: p20-sensitivity under final-v6 on SPACEV Zipf 0.6. Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

globals().update(v6rounds.derive("p20-sensitivity", "p95e-v6-sensitivity"))
