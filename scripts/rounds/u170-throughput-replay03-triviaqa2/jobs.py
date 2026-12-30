"""u170-throughput-replay03-triviaqa2: throughput replay at 0.3% memory, TriviaQA 0.6 (triviaqa2)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), "u170-throughput-replay03-triviaqa2", "replay", "triviaqa", [('triviaqa-ip-0.6', '0.003')], anchor_run='u168-throughput-anchor-triviaqa2')
