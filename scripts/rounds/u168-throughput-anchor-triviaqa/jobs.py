"""u168-throughput-anchor-triviaqa: DiskANN-alone anchor replay (10,000 requests), node check, recordings check, TriviaQA 0.99 (triviaqa)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u168-throughput-anchor-triviaqa", "anchor", "triviaqa", [('triviaqa-ip-0.99', '0.003')], anchor_run=None)
