"""u169-dry-throughput-replay-triviaqa099: dry run of the replay round, TriviaQA 0.99"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u169-dry-throughput-replay-triviaqa099", "replay", "triviaqa", [('triviaqa-ip-0.99', '0.03')], anchor_run=None)
