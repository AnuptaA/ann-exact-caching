"""u171-throughput-row099-spacev: SPACEV 0.99 row in one session (DiskANN alone replayed with each point)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

POINTS = [("spacev-aker-0.99", "0.03"), ("spacev-aker-0.99", "0.01"), ("spacev-aker-0.99", "0.1"), ("spacev-aker-0.99", "0.003")]
tpnew.export(globals(), "u171-throughput-row099-spacev", "replay", "spacev", POINTS, anchor_run="u168-throughput-anchor-spacev", with_none=True)
