"""u113-recal-state-spacev-scale: SPACEV 30M prefix scaling cells at 1% with the complete state taken out of the budget.

ReCal's scale-full-runs jobs on the 30M prefix (Zipf 0.6 and 0.99 at 1%), seeds 0-2, with only the budget changed: 1% of the prefix
minus the largest complete state over the cell's three runs of the scaling round plus a 5% margin. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import state_rerun as sr

sr.make_round(globals(), "u113-recal-state-spacev-scale", ["scale-full-runs"], {
    "spacev-aker-0.6-n30000000_b0.01": 2_398_972,
    "spacev-aker-0.99-n30000000_b0.01": 1_713_564,
}, 0.05)
