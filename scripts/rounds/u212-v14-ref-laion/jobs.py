"""u212-v14-ref-laion: DiskANN alone re-timed in the base point of rc-diffusiondb and compared with its p01e-latency timing (3% limit)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import ref_v14

ref_v14.export(globals(), 'u212-v14-ref-laion', 'laion', ['rc-diffusiondb'], None)
