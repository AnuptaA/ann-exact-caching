"""u105-recal-state-upd-gradual: SPACEV gradual updates on the DiskANN backend (u022 setup) with the complete state taken out of
the budget.

ReCal's variants debt, none and frozen of u022-updates-diskann-gradual, seeds 0-2, with only the budget changed: 1% minus the
variant's largest complete state in the u022 runs plus a 5% margin. The Aker and Proximity+ runs of u022 stand. Untimed."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

os.environ.setdefault("RECAL_UPD_SCHEDULES", "gradual")

import state_rerun as sr

sr.make_round(globals(), "u105-recal-state-upd-gradual", ["u022-updates-diskann-gradual"], {
    "spacev-aker-0.6_upd_gradual_debt": 2_310_328,
    "spacev-aker-0.6_upd_gradual_none": 2_298_400,
    "spacev-aker-0.6_upd_gradual_frozen": 2_550_576,
}, 0.05)
