"""p16c-aker-timed: the timed Aker and Proximity+ steps of p03-aker (tuning and selection are not repeated), with every request timed,
the final Aker status recorded and the byte check exact. Outputs go under this round's name; p06b-replay and p12-drift read them
there (common.aker_timed_run). The name has to sort after the dataset's latest round because the waiter only moves forward:
p03c on TriviaQA, p16c on SPACEV and LAION, p23 on MedRAG (same code).
The timed steps need p03-aker's tuned settings, so p03-aker must have run on the instance."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

spec = importlib.util.spec_from_file_location("p03_aker", Path(__file__).parent.parent / "p03-aker" / "jobs.py")
P03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P03)

RUN = Path(__file__).parent.name
P03.RUN = RUN
bs = P03.bs
out_dir = P03.out_dir
cells = P03.cells


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    return [s for s in P03.post(dataset, cell, budget, threads) if common.is_timed_step(s[0])]


def expected(dataset, cell, budget):
    return [p for p in P03.expected(dataset, cell, budget) if "/baselines/tuned" not in p]
