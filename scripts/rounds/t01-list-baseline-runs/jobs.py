"""t01-list-baseline-runs: manifest of the baseline run files this machine holds (nothing is copied or changed).

Prints the files t02-copy-baseline-runs would upload, what is skipped and why, and how many full-stream run files each Aker
tuning folder holds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "t01-list-baseline-runs"
MODE = "list"
STOP_ON_FAILURE = True


def cells(dataset):
    return [(f"baseline-runs-{MODE}", 0)]


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    out = common.RUNS / RUN / dataset / f"baseline_runs_{MODE}"
    cmd = f"{common.PY} scripts/rounds/t01-list-baseline-runs/collect.py --mode {MODE} --out {out}"
    return [(f"baseline_runs_{MODE}", cmd, str(out / "summary.json"), [])]


def expected(dataset, cell, budget):
    return []
