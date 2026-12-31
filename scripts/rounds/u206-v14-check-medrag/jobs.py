"""u206-v14-check-medrag: medrag: cache-path speed check, then DiskANN-alone anchor replay"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import check_v14

check_v14.export(globals(), "u206-v14-check-medrag", "medrag", "medrag-ip-100k_b0.003_ours", ('medrag-ip-100k', '0.0003'))
