"""u168-throughput-anchor-triviaqa: DiskANN-alone anchor replay (10,000 requests) against the stored throughput, node check of the new budgets, recordings check"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u168-throughput-anchor-triviaqa", "anchor", "triviaqa", [('triviaqa-ip-0.6', '0.003'), ('triviaqa-ip-0.99', '0.003')], anchor_run=None)
