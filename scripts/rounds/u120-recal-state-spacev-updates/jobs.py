"""u120-recal-state-spacev-updates: SPACEV Zipf 0.6 updates on the exact backend (p99zzs3 setup) with the complete state taken out of
the budget.

ReCal's variants debt, none and frozen of p99zzs3-v13-updates (shell inserts and deletes, gradual and burst), seeds 0-2, with only
the budget changed: 1% minus the variant's largest complete state in the p99zzs3 runs plus a 5% margin. The Aker and Proximity+
runs stand. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import state_rerun as sr

sr.make_round(globals(), "u120-recal-state-spacev-updates", ["p99zzs3-v13-updates"], {
    "spacev-aker-0.6_upd_burst_debt": 2_338_124,
    "spacev-aker-0.6_upd_burst_none": 2_338_124,
    "spacev-aker-0.6_upd_burst_frozen": 2_498_288,
    "spacev-aker-0.6_upd_gradual_debt": 2_345_468,
    "spacev-aker-0.6_upd_gradual_none": 2_344_420,
    "spacev-aker-0.6_upd_gradual_frozen": 2_592_232,
}, 0.05)
