"""u170-throughput-replay03-laion: throughput replays at 0.3% memory"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u170-throughput-replay03-laion", "replay", "laion", [('rc-diffusiondb', '0.003')], anchor_run='u168-throughput-anchor-laion')
