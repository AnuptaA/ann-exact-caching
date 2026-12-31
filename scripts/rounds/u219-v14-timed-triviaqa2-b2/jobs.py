"""u219-v14-timed-triviaqa2-b2: ReCal timed recordings on TriviaQA Zipf 0.99 at 0.3% and 3%, v14 code, new budgets"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rerun_v14 as rv

KEYS = [
    'triviaqa-ip-0.99_b0.003_ours|p9zj-newbudgets-v6-tq',
    'triviaqa-ip-0.99_b0.03_ours|p9zj-newbudgets-v6-tq',
]
REPLAYS = []
rv.export(globals(), "u219-v14-timed-triviaqa2-b2", [rv.SPEC[k] for k in KEYS], REPLAYS)
