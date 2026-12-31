"""u219b-v14-timed-triviaqa-b1-retry: ReCal timed recording and replay on TriviaQA Zipf 0.6 at ['0.01'], v14 code, new budgets"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rerun_v14 as rv

KEYS = [
    'triviaqa-ip-0.6_b0.01_ours|p9zi-latency-v6-tq',
]
REPLAYS = [('triviaqa', 'triviaqa-ip-0.6', '0.01', 'triviaqa-ip-0.6_b0.01_ours')]
rv.export(globals(), "u219b-v14-timed-triviaqa-b1-retry", [rv.SPEC[k] for k in KEYS], REPLAYS)
