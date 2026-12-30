"""u169-throughput-replay3-spacev: throughput replays at 3% memory"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u169-throughput-replay3-spacev", "replay", "spacev", [('spacev-aker-0.6', '0.03'), ('spacev-aker-0.99', '0.03')], anchor_run='u168-throughput-anchor-spacev')
