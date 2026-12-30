"""u169-throughput-replay3-triviaqa2: throughput replay at 3% memory, TriviaQA 0.6 (triviaqa2)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u169-throughput-replay3-triviaqa2", "replay", "triviaqa", [('triviaqa-ip-0.6', '0.03')], anchor_run='u168-throughput-anchor-triviaqa2')
