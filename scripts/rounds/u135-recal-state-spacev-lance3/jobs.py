"""u135-recal-state-spacev-lance3: SPACEV LanceDB runs (Zipf 0.6 and 0.99, 1%, seeds 0-2) with the complete state taken out of the budget.

The untimed ReCal jobs of p99zzs7-v13-lance-spacev with only the budget changed: 1% minus the largest complete state of the
source run (seed 0) plus a 5% margin. The timed run and the modeled report are not rerun."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import state_rerun as sr

sr.make_round(globals(), "u135-recal-state-spacev-lance3", ["p99zzs7-v13-lance-spacev"], {
    "spacev-aker-0.6_R100_lancepq": 2_237_776,
    "spacev-aker-0.99_R100_lancepq": 1_486_852,
}, 0.05, seeds=(0, 1, 2))
globals().pop("post", None)
