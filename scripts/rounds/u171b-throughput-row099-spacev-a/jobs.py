"""u171b-throughput-row099-spacev-a: SPACEV 0.99 at 3% and 0.3%, DiskANN alone replayed in the same command"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u171b-throughput-row099-spacev-a", "replay", "spacev", [("spacev-aker-0.99", "0.03"), ("spacev-aker-0.99", "0.003")],
             anchor_run="u168-throughput-anchor-spacev", with_none=True, single=True)
