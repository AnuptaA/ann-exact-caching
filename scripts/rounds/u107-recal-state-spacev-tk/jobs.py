"""u107-recal-state-spacev-tk: SPACEV target sweep and K sweep at 1% with the complete state taken out of the budget.

ReCal's jobs of p95-v6-tsweep (Zipf 0.6, T = 0.8, 0.85, 0.95), p99zzsc-v13-tsweep099 (Zipf 0.99, same T) and p99zzs4-v13-vark
(Zipf 0.99, K = 1 and 5), seeds 0-2, with only the budget changed: 1% minus the job's largest complete state in its source run
plus a 5% margin. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import state_rerun as sr

sr.make_round(globals(), "u107-recal-state-spacev-tk", ["p95-v6-tsweep", "p99zzsc-v13-tsweep099", "p99zzs4-v13-vark"], {
    "spacev-aker-0.6_T0.8": 2_271_400,
    "spacev-aker-0.6_T0.85": 2_293_788,
    "spacev-aker-0.6_T0.95": 2_390_392,
    "spacev-aker-0.99_T0.8": 1_340_416,
    "spacev-aker-0.99_T0.85": 1_407_768,
    "spacev-aker-0.99_T0.95": 1_589_776,
    "spacev-aker-0.99_k1": 685_652,
    "spacev-aker-0.99_k5": 1_064_776,
}, 0.05)
