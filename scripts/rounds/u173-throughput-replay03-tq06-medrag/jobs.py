"""u173-throughput-replay03-tq06-medrag: TriviaQA 0.6 at 0.3% on medrag"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u173-throughput-replay03-tq06-medrag", "replay", "triviaqa", [("triviaqa-ip-0.6", "0.003")],
             anchor_run="u172-throughput-anchor-tq06-medrag")
