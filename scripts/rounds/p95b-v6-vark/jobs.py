"""p95b-v6-vark: p09-vark under final-v6 on SPACEV Zipf 0.6 (arms keep their own R and K'max; only the preset changes). Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

globals().update(v6rounds.derive("p09-vark", "p95b-v6-vark"))
