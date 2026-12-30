"""u180-throughput-listcheck-spacev: SPACEV 0.99 node check with the 5,000-sample list only (no fallback)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u180-throughput-listcheck-spacev", "check", "spacev", [("spacev-aker-0.99", "0.003")], check_budgets=["0.003", "0.03"])
