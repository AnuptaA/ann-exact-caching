"""u228c-v14-replay-ours-triviaqa2-b1: throughput replay of the new ReCal recordings at [('triviaqa-ip-0.6', '0.03')] ReCal arm only"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), 'u228c-v14-replay-ours-triviaqa2-b1', 'replay', 'triviaqa', [('triviaqa-ip-0.6', '0.03')], anchor_run='u196-throughput-check-triviaqa2', only=('ours',))
