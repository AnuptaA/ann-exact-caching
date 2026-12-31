"""u225-v14-ref-triviaqa2: DiskANN alone re-timed in the base point of triviaqa-ip-0.6, triviaqa-ip-0.99 and compared with its p01e-latency timing (3% limit)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import ref_v14

ref_v14.export(globals(), 'u225-v14-ref-triviaqa2', 'triviaqa', ['triviaqa-ip-0.6', 'triviaqa-ip-0.99'], 'triviaqa')
