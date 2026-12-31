"""u235-v14-timed-triviaqa2-b3: TriviaQA memory-split recordings, v14 code, new budgets"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rerun_v14 as rv

KEYS = [
    'triviaqa-ip-0.6_b0.01_phi0.25_ours|p9zi-latency-v6-tq',
    'triviaqa-ip-0.6_b0.01_phi0.5_ours|p9zi-latency-v6-tq',
    'triviaqa-ip-0.6_b0.01_phi0.75_ours|p9zi-latency-v6-tq',
    'triviaqa-ip-0.99_b0.01_phi0.5_ours|p9zi-latency-v6-tq',
]
REPLAYS = []
rv.export(globals(), "u235-v14-timed-triviaqa2-b3", [rv.SPEC[k] for k in KEYS], REPLAYS)
