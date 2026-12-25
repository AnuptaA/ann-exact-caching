"""p93-spacev-r128-labels: SPACEV Zipf 0.6 deep-list labels at R = 128 (the stored lists are 500 deep, searched at a longer list than the tuned L = 128). DiskANN at the cell's tuned search list and
beam, every distinct request of the stream searched at max(L, 128) with 128 results; answers stay the k = 10 file's. Writes
results/backends/<cell>-r128/diskann.npz. Labels only, no replay: it reads the disk but is not timed, so it must not overlap a
timed job on the instance."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p93-spacev-r128-labels"
PY_ANN = os.environ.get("RECAL_PY_ANN", ".venv-ann/bin/python")
R = 128
CELLS = {"triviaqa": [], "laion": [], "spacev": [("spacev-aker-0.6", 0.01)], "medrag": []}


def cells(dataset):
    return CELLS[dataset]


def labels_dir(cell):
    """Dry runs write to a separate folder so the real labels are never taken from a trimmed build."""
    return f"{common.RES}/backends/{cell}-r{R}" + ("-dry" if common.DRY else "")


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    out = labels_dir(cell)
    cmd = f"PYTHONPATH=. {PY_ANN} simulations/approximate_hits/deep_labels.py --workload {cell} --R {R} --narrower --out {out}"
    if common.DRY:
        cmd += f" --limit {common.DRY_QUERIES}"
    return [(f"{cell}_labels", cmd, f"{out}/diskann.npz", [f"{out}/diskann.json"])]


def expected(dataset, cell, budget):
    return [f"{cell}_labels/{f}" for f in ("DONE", "diskann.json")]
