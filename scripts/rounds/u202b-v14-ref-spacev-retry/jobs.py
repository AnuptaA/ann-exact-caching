"""u202b-v14-ref-spacev-retry: DiskANN alone re-timed in the base point of spacev-aker-0.6, spacev-aker-0.99 and compared with its p01e-latency timing (3% limit)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import ref_v14

ref_v14.export(globals(), 'u202b-v14-ref-spacev-retry', 'spacev', ['spacev-aker-0.6', 'spacev-aker-0.99'], None)
