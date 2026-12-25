"""p99zzsg-v13-latency099-newbudgets: ReCal timed at 0.3% and 3% on SPACEV Zipf 0.99 under final-v6 (R = 100, max_ball_k = 50), as
p63-latency-newbudgets: single-client latency, misses charged p01e-latency's _base deep query. The node-cache points are not
measured again. Timed steps, serial on an idle instance."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

Z = v6rounds.load("p99zzs9-v6-spacev099-latency")
RUN = "p99zzsg-v13-latency099-newbudgets"
Z.RUN = RUN
CELL = Z.CELL
STOP_ON_FAILURE = True
BUDGETS = (0.003, 0.03)


def cells(dataset):
    return [(CELL, b) for b in BUDGETS] if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    base_lat = Z.old_root(dataset) / f"{cell}_base" / Z.P01.DEEP_LAT
    return [Z.ours_step(dataset, f"{cell}_b{budget:g}_ours", cell, budget, base_lat, budget)]


def expected(dataset, cell, budget):
    return [f"{cell}_b{budget:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
