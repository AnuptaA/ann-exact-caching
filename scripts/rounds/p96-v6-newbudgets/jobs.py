"""p96-v6-newbudgets: p61-headline-newbudgets under final-v6 on SPACEV Zipf 0.6 (0.3% and 3%, seed 0). Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

globals().update(v6rounds.derive("p61-headline-newbudgets", "p96-v6-newbudgets"))
