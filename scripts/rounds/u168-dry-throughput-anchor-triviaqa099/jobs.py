"""u168-dry-throughput-anchor-triviaqa099: dry run of the anchor round, TriviaQA 0.99"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u168-dry-throughput-anchor-triviaqa099", "anchor", "triviaqa", [('triviaqa-ip-0.99', '0.003')], anchor_run=None)
