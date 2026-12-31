"""u217-v14-untimed-laion: LAION untimed groups (headline, shift, T sweep, ablation, LanceDB, sensitivity), v14 code, new budgets"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rerun_v14 as rv

KEYS = [
    'rc-diffusiondb_ballk_s0|pb2-v6-ablations',
    'rc-diffusiondb_bestball_s0|pb2-v6-ablations',
    'rc-diffusiondb_nocal_s0|pb2-v6-ablations',
    'rc-diffusiondb_nocalib_s0|pb2-v6-ablations',
    'rc-diffusiondb_nodebt_s0|pb2-v6-ablations',
    'rc-diffusiondb_oracle_s0|pb2-v6-ablations',
    'rc-diffusiondb_sq4_s0|pb2-v6-ablations',
    'rc-diffusiondb_b0.01_s0|pb1-v6-headline',
    'rc-diffusiondb_b0.01_s1|pb1-v6-headline',
    'rc-diffusiondb_b0.01_s2|pb1-v6-headline',
    'rc-diffusiondb_b0.03_s0|pb1-v6-headline',
    'rc-diffusiondb_b0.03_s1|pb1-v6-headline',
    'rc-diffusiondb_b0.03_s2|pb1-v6-headline',
    'rc-diffusiondb_b0.1_s0|pb1-v6-headline',
    'rc-diffusiondb_b0.1_s1|pb1-v6-headline',
    'rc-diffusiondb_b0.1_s2|pb1-v6-headline',
    'rc-diffusiondb_drift_debt_s0|pb5-v6-drift',
    'rc-diffusiondb_drift_none_s0|pb5-v6-drift',
    'rc-diffusiondb_oracleA_s0|pb5-v6-drift',
    'rc-diffusiondb_oracleB_s0|pb5-v6-drift',
    'rc-diffusiondb_T0.85_s0|pb3-v6-tsweep',
    'rc-diffusiondb_T0.8_s0|pb3-v6-tsweep',
    'rc-diffusiondb_T0.95_s0|pb3-v6-tsweep',
    'rc-diffusiondb_R100_lancepq_s0|pb7-v13-lance',
    'rc-diffusiondb_b0.1_R100_lancepq_s0|pb7-v13-lance',
    'rc-diffusiondb_batch_double_s0|pb4-v6-sensitivity',
    'rc-diffusiondb_batch_half_s0|pb4-v6-sensitivity',
    'rc-diffusiondb_centers_double_s0|pb4-v6-sensitivity',
    'rc-diffusiondb_centers_half_s0|pb4-v6-sensitivity',
    'rc-diffusiondb_freeball_double_s0|pb4-v6-sensitivity',
    'rc-diffusiondb_freeball_half_s0|pb4-v6-sensitivity',
    'rc-diffusiondb_scoreballs_double_s0|pb4-v6-sensitivity',
    'rc-diffusiondb_scoreballs_half_s0|pb4-v6-sensitivity',
    'rc-diffusiondb_window_double_s0|pb4-v6-sensitivity',
    'rc-diffusiondb_window_half_s0|pb4-v6-sensitivity',
]
REPLAYS = []
rv.export(globals(), "u217-v14-untimed-laion", [rv.SPEC[k] for k in KEYS], REPLAYS)
