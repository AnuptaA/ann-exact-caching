"""u182-throughput-row099-03pct-spacev: SPACEV 0.99 at 0.3% with the 5,000-sample node list, stored DiskANN alone"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u182-throughput-row099-03pct-spacev", "replay", "spacev", [("spacev-aker-0.99", "0.003")],
             anchor_run="u180-throughput-listcheck-spacev")
