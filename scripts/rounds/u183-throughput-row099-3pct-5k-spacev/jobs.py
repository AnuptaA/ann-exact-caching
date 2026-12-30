"""u183-throughput-row099-3pct-5k-spacev: SPACEV 0.99 at budget 0.03 with the 5,000-sample node list (short load accepted), stored DiskANN alone"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u183-throughput-row099-3pct-5k-spacev", "replay", "spacev", [("spacev-aker-0.99", "0.03")], anchor_run="u180-throughput-listcheck-spacev")
