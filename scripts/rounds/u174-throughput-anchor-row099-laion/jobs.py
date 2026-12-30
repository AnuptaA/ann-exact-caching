"""u174-throughput-anchor-row099-laion: SPACEV 0.99 on laion, DiskANN-alone anchor, node check, recordings check"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u174-throughput-anchor-row099-laion", "anchor", "spacev", [("spacev-aker-0.99", "0.01")], anchor_run=None,
             check_budgets=["0.01", "0.1"])
