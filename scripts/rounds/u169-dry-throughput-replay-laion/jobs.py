"""u169-dry-throughput-replay-laion: dry run of the replay round"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u169-dry-throughput-replay-laion", "replay", "laion", [('rc-diffusiondb', '0.03')], anchor_run=None)
