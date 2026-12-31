"""u208-v14-timed-laion: ReCal timed recordings on LAION (1%, 3%, 10%), memory splits, LanceDB timed runs and replays at 1% and 10%, v14 code, new budgets"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rerun_v14 as rv

KEYS = [
    'rc-diffusiondb_b0.01_ours|pa8-v6-latency',
    'rc-diffusiondb_b0.03_ours|pa8-v6-latency',
    'rc-diffusiondb_b0.1_ours|pa8-v6-latency',
    'rc-diffusiondb_b0.01_phi0.5_ours|u163-recal-state-timed-laion-split',
    'rc-diffusiondb_b0.01_phi0.75_ours|u163-recal-state-timed-laion-split',
    'rc-diffusiondb_R100_lancepq_timed_s0|pb7-v13-lance',
    'rc-diffusiondb_b0.1_R100_lancepq_timed_s0|pb7-v13-lance',
]
REPLAYS = [('laion', 'rc-diffusiondb', '0.01', 'rc-diffusiondb_b0.01_ours'), ('laion', 'rc-diffusiondb', '0.1', 'rc-diffusiondb_b0.1_ours')]
rv.export(globals(), "u208-v14-timed-laion", [rv.SPEC[k] for k in KEYS], REPLAYS)
