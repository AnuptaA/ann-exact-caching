"""u168-throughput-anchor-triviaqa2: DiskANN-alone anchor replay (10,000 requests), node check, recordings check, TriviaQA 0.6 (triviaqa2)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u168-throughput-anchor-triviaqa2", "anchor", "triviaqa", [('triviaqa-ip-0.6', '0.003')], anchor_run=None)
