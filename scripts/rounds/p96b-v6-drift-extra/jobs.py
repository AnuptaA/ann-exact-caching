"""p96b-v6-drift-extra: p21-drift-extra under final-v6 on SPACEV Zipf 0.6: the extra drift stream (debt, none, hold) and the unservable shift. Untimed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import v6rounds

globals().update(v6rounds.derive("p21-drift-extra", "p96b-v6-drift-extra"))
