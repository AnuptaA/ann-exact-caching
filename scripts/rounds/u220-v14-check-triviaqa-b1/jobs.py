"""u220-v14-check-triviaqa-b1: triviaqa: cache-path speed check, then DiskANN-alone anchor replay"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import check_v14

check_v14.export(globals(), "u220-v14-check-triviaqa-b1", "triviaqa", "triviaqa-ip-0.99_b0.003_ours", ('triviaqa-ip-0.6', '0.003'))
