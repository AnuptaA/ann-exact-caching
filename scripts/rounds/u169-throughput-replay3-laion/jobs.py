"""u169-throughput-replay3-laion: throughput replays at 3% memory"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u169-throughput-replay3-laion", "replay", "laion", [('rc-diffusiondb', '0.03')], anchor_run='u168-throughput-anchor-laion')
