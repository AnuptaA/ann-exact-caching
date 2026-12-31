"""u214-v14-check-laion: laion: cache-path speed check, then DiskANN-alone anchor replay"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import check_v14

check_v14.export(globals(), "u214-v14-check-laion", "laion", "rc-diffusiondb_b0.01_ours", ('rc-diffusiondb', '0.003'))
