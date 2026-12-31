"""u223-v14-timed-triviaqa-b3: ReCal timed recording and replay on TriviaQA Zipf 0.99 at ['0.01', '0.1'], v14 code, new budgets"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rerun_v14 as rv

KEYS = [
    'triviaqa-ip-0.99_b0.01_ours|p9zi-latency-v6-tq',
    'triviaqa-ip-0.99_b0.1_ours|p9zi-latency-v6-tq',
]
REPLAYS = [('triviaqa', 'triviaqa-ip-0.99', '0.01', 'triviaqa-ip-0.99_b0.01_ours'), ('triviaqa', 'triviaqa-ip-0.99', '0.1', 'triviaqa-ip-0.99_b0.1_ours')]
rv.export(globals(), "u223-v14-timed-triviaqa-b3", [rv.SPEC[k] for k in KEYS], REPLAYS, ours_only=True)
