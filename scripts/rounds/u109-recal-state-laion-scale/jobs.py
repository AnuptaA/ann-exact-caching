"""u109-recal-state-laion-scale: SPACEV 3M prefix scaling cells with the complete state taken out of the budget.

ReCal's scale-full-runs jobs on the 3M prefix (Zipf 0.6 at 1% and 10%, Zipf 0.99 at 1%), seeds 0-2, with only the budget changed:
the cell's budget minus the largest complete state over its three runs of the scaling round plus a 5% margin. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import state_rerun as sr

sr.make_round(globals(), "u109-recal-state-laion-scale", ["scale-full-runs"], {
    "spacev-aker-0.6-n3000000_b0.01": 2_350_096,
    "spacev-aker-0.99-n3000000_b0.01": 1_528_156,
    "spacev-aker-0.6-n3000000_b0.1": 2_160_456,
}, 0.05)
