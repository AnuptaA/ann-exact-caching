"""u153a-readonly-backend-label-check: read-only comparison of the default and the sized DiskANN label files of a machine.

One step per machine, a few seconds, no timed work. Results only in this round's folder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "u153a-readonly-backend-label-check"
CELLS = {"spacev": "spacev-aker-0.6", "laion": "rc-diffusiondb", "medrag": "medrag-ip-100k", "triviaqa": "triviaqa-ip-0.6",
         "triviaqa2": "triviaqa-ip-0.6"}


def cells(dataset):
    return [(CELLS[dataset], 0.01)] if dataset in CELLS else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    out = common.RUNS / RUN / dataset / "label_check" / "label_check.json"
    cmd = f"{common.PY} scripts/rounds/{RUN}/label_check.py --out {out}"
    return [("label_check", cmd, str(out), [])]


def expected(dataset, cell, budget):
    return ["label_check/label_check.json"]
