"""u234-v14-anchor-triviaqa2-b2: DiskANN-alone anchor replay (10,000 requests) against the stored throughput, node check"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import tpnew

tpnew.export(globals(), 'u234-v14-anchor-triviaqa2-b2', 'anchor', 'triviaqa', [('triviaqa-ip-0.99', '0.003')], anchor_run=None)
