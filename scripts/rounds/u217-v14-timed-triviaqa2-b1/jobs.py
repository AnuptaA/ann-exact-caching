"""u217-v14-timed-triviaqa2-b1: ReCal timed recording on TriviaQA Zipf 0.6 at 3%, v14 code, new budgets"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rerun_v14 as rv

KEYS = [
    'triviaqa-ip-0.6_b0.03_ours|p9zj-newbudgets-v6-tq',
]
REPLAYS = []
rv.export(globals(), "u217-v14-timed-triviaqa2-b1", [rv.SPEC[k] for k in KEYS], REPLAYS)
