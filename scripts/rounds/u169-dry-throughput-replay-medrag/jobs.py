"""u169-dry-throughput-replay-medrag: dry run of the replay round"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u169-dry-throughput-replay-medrag", "replay", "medrag", [('medrag-ip-100k', '0.0003')], anchor_run=None)
