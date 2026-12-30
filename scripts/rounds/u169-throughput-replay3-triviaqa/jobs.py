"""u169-throughput-replay3-triviaqa: throughput replays at 3% memory"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u169-throughput-replay3-triviaqa", "replay", "triviaqa", [('triviaqa-ip-0.6', '0.03'), ('triviaqa-ip-0.99', '0.03')], anchor_run='u168-throughput-anchor-triviaqa')
