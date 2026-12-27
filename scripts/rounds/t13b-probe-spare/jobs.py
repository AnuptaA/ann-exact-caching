"""t13b-probe-spare: read-only probe (spare machines) of free disk, memory and data folders. Changes nothing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "t13b-probe-spare"
HERE = f"scripts/rounds/{RUN}"


def cells(dataset):
    return [common.CELLS[dataset]]


def jobs(dataset, cell, budget, threads):
    return []


def step_dir(dataset):
    return common.RUNS / RUN / dataset / "probe"


def post(dataset, cell, budget, threads):
    out = step_dir(dataset)
    return [("probe", f"{common.PY} {HERE}/probe.py {out}", str(out / "probe.json"), [])]


def expected(dataset, cell, budget):
    return [str(step_dir(dataset) / "probe.json")]
