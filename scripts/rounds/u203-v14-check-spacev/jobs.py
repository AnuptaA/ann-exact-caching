"""u203-v14-check-spacev: spacev: cache-path speed check, then DiskANN-alone anchor replay"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import check_v14

check_v14.export(globals(), "u203-v14-check-spacev", "spacev", "spacev-aker-0.99_b0.03_ours", ('spacev-aker-0.6', '0.003'))
