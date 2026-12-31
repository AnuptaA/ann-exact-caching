"""u202-v14-ref-spacev: DiskANN alone re-timed in the base point of spacev-aker-0.6, spacev-aker-0.99 and compared with its p01e-latency timing (3% limit)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import ref_v14

ref_v14.export(globals(), 'u202-v14-ref-spacev', 'spacev', ['spacev-aker-0.6', 'spacev-aker-0.99'], None)
