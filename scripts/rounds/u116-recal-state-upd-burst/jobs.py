"""u116-recal-state-upd-burst: SPACEV burst updates on the DiskANN backend (u017 setup) with the complete state taken out of
the budget.

ReCal's variants debt, none and frozen of u017-updates-diskann-burst, seeds 0-2, with only the budget changed: 1% minus the
variant's largest complete state in the u017 runs plus a 5% margin. The Aker and Proximity+ runs of u017 stand. Untimed."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

os.environ.setdefault("RECAL_UPD_SCHEDULES", "burst")

import state_rerun as sr

sr.make_round(globals(), "u116-recal-state-upd-burst", ["u017-updates-diskann-burst"], {
    "spacev-aker-0.6_upd_burst_debt": 2_291_116,
    "spacev-aker-0.6_upd_burst_none": 2_291_116,
    "spacev-aker-0.6_upd_burst_frozen": 2_426_208,
}, 0.05)
