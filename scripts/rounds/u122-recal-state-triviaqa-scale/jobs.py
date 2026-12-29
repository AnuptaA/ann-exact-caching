"""u122-recal-state-triviaqa-scale: SPACEV 1M prefix scaling cells at 10% with the complete state taken out of the budget.

ReCal's scale-full-runs jobs on the 1M prefix (Zipf 0.6 and 0.99 at 10%), seeds 0-2, with only the budget changed: 10% of the prefix
minus the largest complete state over the cell's three runs of the scaling round plus a 5% margin. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import state_rerun as sr

sr.make_round(globals(), "u122-recal-state-triviaqa-scale", ["scale-full-runs"], {
    "spacev-aker-0.6-n1000000_b0.1": 2_164_164,
    "spacev-aker-0.99-n1000000_b0.1": 1_453_812,
}, 0.05)
