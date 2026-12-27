"""t11-medrag-qv003-fullfiles: read-only list of the first_full_* and full_* run files of MedRAG 0.03% QVCache (numbers only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "t11-medrag-qv003-fullfiles"
CELL = "medrag-ip-100k"
BUDGET = "0.0003"
STOP_ON_FAILURE = True


def cells(dataset):
    return [(CELL, float(BUDGET))] if dataset == "medrag" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    out = common.RUNS / RUN / dataset / "fullfiles" / "fullfiles.json"
    cmd = (f"{common.PY} scripts/rounds/{RUN}/collect.py --res qvcache_det_diskann --cell {cell} --budget {BUDGET} "
           f"--out {out}")
    return [("fullfiles", cmd, str(out), [])]


def expected(dataset, cell, budget):
    return []
