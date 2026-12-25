"""p99zzs3-v13-updates: p11-updates under final-v6 on v13 for SPACEV Zipf 0.6 (exact backend, R = 100, max_ball_k = 50): shell inserts
and deletes, gradual and burst, seeds 0 and 1, variants frozen, none and debt. The Aker and Proximity+ update runs of p11-updates
stand and are not rerun. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

RUN = "p99zzs3-v13-updates"
_src = v6rounds.derive("p11-updates", RUN)
cells = _src["cells"]
jobs = _src["jobs"]


def post(dataset, cell, budget, threads):
    return []


def expected(dataset, cell, budget):
    return [f for f in _src["expected"](dataset, cell, budget) if "_aker/" not in f and "_prox/" not in f]
