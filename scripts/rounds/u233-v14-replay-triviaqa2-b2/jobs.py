"""u233-v14-replay-triviaqa2-b2: throughput replay of the new ReCal recordings at [('triviaqa-ip-0.99', '0.003'), ('triviaqa-ip-0.99', '0.03')] with the stored baselines"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), 'u233-v14-replay-triviaqa2-b2', 'replay', 'triviaqa', [('triviaqa-ip-0.99', '0.003'), ('triviaqa-ip-0.99', '0.03')], anchor_run='u232-v14-anchor-triviaqa2-pre99', only=('ours',))
