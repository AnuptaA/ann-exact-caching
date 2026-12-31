"""u204-v14-untimed-spacev: SPACEV headline (3 seeds) and LanceDB untimed runs, v14 code, new budgets"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rerun_v14 as rv

KEYS = [
    'spacev-aker-0.6_b0.1_s0|p94c-v6-headline-v13',
    'spacev-aker-0.6_b0.1_s1|p94c-v6-headline-v13',
    'spacev-aker-0.6_b0.1_s2|p94c-v6-headline-v13',
    'spacev-aker-0.99_b0.1_s0|p99zzsa-v13-headline099',
    'spacev-aker-0.99_b0.1_s1|p99zzsa-v13-headline099',
    'spacev-aker-0.99_b0.1_s2|p99zzsa-v13-headline099',
    'spacev-aker-0.99_b0.03_s0|p99zzsb-v13-newbudgets099',
    'spacev-aker-0.99_b0.03_s1|p99zzsb-v13-newbudgets099',
    'spacev-aker-0.99_b0.03_s2|p99zzsb-v13-newbudgets099',
    'spacev-aker-0.6_b0.1_R100_lancepq_s0|p99zzs7-v13-lance-spacev',
    'spacev-aker-0.99_b0.1_R100_lancepq_s0|p99zzs7-v13-lance-spacev',
    'triviaqa-ip-0.6_R100_lancepq_s0|p99zzs8-v13-tq-lance-spacev',
    'triviaqa-ip-0.6_b0.1_R100_lancepq_s0|p99zzs8-v13-tq-lance-spacev',
    'triviaqa-ip-0.99_R100_lancepq_s0|p99zzs8-v13-tq-lance-spacev',
    'triviaqa-ip-0.99_b0.1_R100_lancepq_s0|p99zzs8-v13-tq-lance-spacev',
]
REPLAYS = []
rv.export(globals(), "u204-v14-untimed-spacev", [rv.SPEC[k] for k in KEYS], REPLAYS)
