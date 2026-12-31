"""u202a-v14-anchor-replay-spacev: ReCal-only throughput replay of 0.99 at 3% on the u203 recording (the preceding anchor is the one of u204)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), 'u202a-v14-anchor-replay-spacev', 'replay', 'spacev', [('spacev-aker-0.99', '0.03')], anchor_run='u180-throughput-listcheck-spacev', only=('ours',))
