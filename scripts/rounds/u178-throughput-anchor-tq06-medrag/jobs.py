"""u178-throughput-anchor-tq06-medrag: TriviaQA 0.6 on medrag, DiskANN-alone anchor, node check, recordings check"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u178-throughput-anchor-tq06-medrag", "anchor", "triviaqa", [("triviaqa-ip-0.6", "0.003")], anchor_run=None,
             check_budgets=["0.003"])
