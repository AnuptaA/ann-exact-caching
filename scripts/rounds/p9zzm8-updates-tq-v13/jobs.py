"""p9zzm8-updates-tq-v13: ReCal's arms of p11-updates for TriviaQA Zipf 0.6 (1%) on the exact backend under the final-v6 preset on the v13
core: shell inserts and deletes, gradual and burst, seeds 0 and 1, variants frozen, none and debt. The exact backend keeps R = 100,
max_ball_k = 50. The baselines (Aker, Proximity+) stay as in p11-updates. Hosted on the MedRAG instance, untimed; new round name,
existing results untouched."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6wrap

RUN = "p9zzm8-updates-tq-v13"
_M = v6wrap.load("p11-updates", RUN)
v6wrap.export(_M, globals())


def post(dataset, cell, budget, threads):
    return []


def expected(dataset, cell, budget):
    return [f"{cell}_upd_{schedule}_{variant}_s{seed}/{f}" for seed in _M.SEEDS for schedule in _M.SCHEDULES
            for variant in _M.variants(schedule) for f in ("ogreedy.json", "DONE")]
