"""u208-v14-ref-medrag: DiskANN alone re-timed in the base point of medrag-ip-100k and compared with its p01e-latency timing (3% limit)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import ref_v14

ref_v14.export(globals(), 'u208-v14-ref-medrag', 'medrag', ['medrag-ip-100k'], None)
