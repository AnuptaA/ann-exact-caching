"""u205-v14-replay-spacev: throughput replay of the new ReCal recordings at [('spacev-aker-0.99', '0.03')] with the stored baselines"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), 'u205-v14-replay-spacev', 'replay', 'spacev', [('spacev-aker-0.99', '0.03')], anchor_run='u180-throughput-listcheck-spacev', only=('ours',))
