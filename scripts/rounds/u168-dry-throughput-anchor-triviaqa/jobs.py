"""u168-dry-throughput-anchor-triviaqa: dry run of the anchor round"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u168-dry-throughput-anchor-triviaqa", "anchor", "triviaqa", [('triviaqa-ip-0.6', '0.003'), ('triviaqa-ip-0.99', '0.003')], anchor_run=None)
