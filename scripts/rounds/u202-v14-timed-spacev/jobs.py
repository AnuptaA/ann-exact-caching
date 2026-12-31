"""u202-v14-timed-spacev: ReCal timed recordings on SPACEV (latency, 10% and 3%), the replays at 10% and LanceDB timed runs, v14 code, new budgets"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rerun_v14 as rv

KEYS = [
    'spacev-aker-0.6_b0.1_ours|p99zzs1-v6-spacev-latency',
    'spacev-aker-0.99_b0.1_ours|p99zzs9-v6-spacev099-latency',
    'spacev-aker-0.99_b0.03_ours|p99zzsg-v13-latency099-newbudgets',
    'spacev-aker-0.6_R100_lancepq_timed_s0|p99zzs7-v13-lance-spacev',
    'spacev-aker-0.6_b0.1_R100_lancepq_timed_s0|p99zzs7-v13-lance-spacev',
    'spacev-aker-0.99_R100_lancepq_timed_s0|p99zzs7-v13-lance-spacev',
    'spacev-aker-0.99_b0.1_R100_lancepq_timed_s0|p99zzs7-v13-lance-spacev',
    'triviaqa-ip-0.6_R100_lancepq_timed_s0|p99zzs8-v13-tq-lance-spacev',
    'triviaqa-ip-0.6_b0.1_R100_lancepq_timed_s0|p99zzs8-v13-tq-lance-spacev',
    'triviaqa-ip-0.99_R100_lancepq_timed_s0|p99zzs8-v13-tq-lance-spacev',
    'triviaqa-ip-0.99_b0.1_R100_lancepq_timed_s0|p99zzs8-v13-tq-lance-spacev',
]
REPLAYS = [('spacev', 'spacev-aker-0.6', '0.1', 'spacev-aker-0.6_b0.1_ours'), ('spacev', 'spacev-aker-0.99', '0.1', 'spacev-aker-0.99_b0.1_ours')]
rv.export(globals(), "u202-v14-timed-spacev", [rv.SPEC[k] for k in KEYS], REPLAYS)
