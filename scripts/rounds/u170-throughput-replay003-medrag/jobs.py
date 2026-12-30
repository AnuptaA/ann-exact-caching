"""u170-throughput-replay003-medrag: throughput replay at 0.03% memory"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u170-throughput-replay003-medrag", "replay", "medrag", [('medrag-ip-100k', '0.0003')], anchor_run='u168-throughput-anchor-medrag')
