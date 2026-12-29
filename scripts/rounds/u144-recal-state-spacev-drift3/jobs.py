"""u144-recal-state-spacev-drift3: SPACEV Zipf 0.6 drift arms of ReCal (1%, seeds 0-2, untimed) with the complete state taken out of
the budget.

Multishift stream (p99zzs2-v6-spacev-drift-replay): debt and none, the timed arguments dropped. Abrupt-shift stream
(p96b-v6-drift-extra): debt, none, hold and the unservable shift. Budget = 1% minus the largest complete state of the source run
plus a 5% margin. Aker, Proximity+ and QVCache runs stand."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import state_rerun as sr

TIMING = re.compile(r" --timing[-_](?:compose[-_]every|compose|every) \S+")

sr.make_round(globals(), "u144-recal-state-spacev-drift3", ["p96b-v6-drift-extra", "p99zzs2-v6-spacev-drift-replay"], {
    "spacev-aker-0.6_shift_debt": 2_253_892,
    "spacev-aker-0.6_shift_none": 2_248_164,
    "spacev-aker-0.6_shift_hold": 1_535_768,
    "spacev-aker-0.6_unservable_ours": 1_964_952,
    "spacev-aker-0.6_drift_debt_timed": 2_236_348,
    "spacev-aker-0.6_drift_none_timed": 2_236_348,
}, 0.05, seeds=(0, 1, 2))
_post = post


def post(dataset, cell, budget, threads):
    return [(name, TIMING.sub("", cmd), expect, rest) for name, cmd, expect, rest in _post(dataset, cell, budget, threads)]
