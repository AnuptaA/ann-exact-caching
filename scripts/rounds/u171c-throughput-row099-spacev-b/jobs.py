"""u171c-throughput-row099-spacev-b: SPACEV 0.99 at 1% and 10%, DiskANN alone replayed in the same command"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u171c-throughput-row099-spacev-b", "replay", "spacev", [("spacev-aker-0.99", "0.01"), ("spacev-aker-0.99", "0.1")],
             anchor_run="u168-throughput-anchor-spacev", with_none=True, single=True)
