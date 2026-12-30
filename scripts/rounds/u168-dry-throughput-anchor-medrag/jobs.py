"""u168-dry-throughput-anchor-medrag: dry run of the anchor round"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u168-dry-throughput-anchor-medrag", "anchor", "medrag", [('medrag-ip-100k', '0.0003')], anchor_run=None)
