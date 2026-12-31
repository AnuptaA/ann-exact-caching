"""u209-v14-timed-medrag: ReCal timed recording at 0.3% and the memory-split recordings on MedRAG, replay at 0.3%, v14 code, new budgets"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rerun_v14 as rv

KEYS = [
    'medrag-ip-100k_b0.003_ours|p9zza-latency-v6',
    'medrag-ip-100k_b0.001_phi0.25_ours|p9zza-latency-v6',
    'medrag-ip-100k_b0.001_phi0.5_ours|p9zza-latency-v6',
    'medrag-ip-100k_b0.001_phi0.75_ours|p9zza-latency-v6',
]
REPLAYS = [('medrag', 'medrag-ip-100k', '0.003', 'medrag-ip-100k_b0.003_ours')]
rv.export(globals(), "u209-v14-timed-medrag", [rv.SPEC[k] for k in KEYS], REPLAYS)
