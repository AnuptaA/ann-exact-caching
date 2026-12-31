"""u246b-v14-untimed-triviaqa3: TriviaQA headline (Zipf 0.6 and 0.99, 3 seeds, all budgets), v14 code, new budgets"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rerun_v14 as rv

KEYS = [
    'triviaqa-ip-0.6_b0.01_s0|p9zle-headline-v13-tq',
    'triviaqa-ip-0.6_b0.01_s1|p9zle-headline-v13-tq',
    'triviaqa-ip-0.6_b0.01_s2|p9zle-headline-v13-tq',
    'triviaqa-ip-0.6_b0.03_s0|p9zle-headline-v13-tq',
    'triviaqa-ip-0.6_b0.03_s1|p9zle-headline-v13-tq',
    'triviaqa-ip-0.6_b0.03_s2|p9zle-headline-v13-tq',
    'triviaqa-ip-0.6_b0.1_s0|p9zle-headline-v13-tq',
    'triviaqa-ip-0.6_b0.1_s1|p9zle-headline-v13-tq',
    'triviaqa-ip-0.6_b0.1_s2|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.003_s0|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.003_s1|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.003_s2|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.01_s0|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.01_s1|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.01_s2|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.03_s0|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.03_s1|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.03_s2|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.1_s0|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.1_s1|p9zle-headline-v13-tq',
    'triviaqa-ip-0.99_b0.1_s2|p9zle-headline-v13-tq',
]
REPLAYS = []
rv.export(globals(), "u246b-v14-untimed-triviaqa3", [rv.SPEC[k] for k in KEYS], REPLAYS)
