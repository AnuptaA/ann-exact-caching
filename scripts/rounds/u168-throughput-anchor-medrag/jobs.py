"""u168-throughput-anchor-medrag: DiskANN-alone anchor replay (10,000 requests) against the stored throughput, node check of the new budgets, recordings check"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u168-throughput-anchor-medrag", "anchor", "medrag", [('medrag-ip-100k', '0.0003')], anchor_run=None)
