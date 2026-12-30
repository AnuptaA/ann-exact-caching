"""u168-dry-throughput-anchor-laion: dry run of the anchor round"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u168-dry-throughput-anchor-laion", "anchor", "laion", [('rc-diffusiondb', '0.003')], anchor_run=None)
