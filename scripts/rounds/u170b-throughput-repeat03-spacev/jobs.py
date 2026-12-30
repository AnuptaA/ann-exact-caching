"""u170b-throughput-repeat03-spacev: repeat of Proximity+ then ReCal, SPACEV 0.6 at 0.3%"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u170b-throughput-repeat03-spacev", "replay", "spacev", [("spacev-aker-0.6", "0.003")],
             anchor_run="u168-throughput-anchor-spacev", only=("proximity", "ours"))
