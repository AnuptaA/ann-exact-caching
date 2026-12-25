"""p77-r1000-labels: TriviaQA deep-list labels at R = 1000 for the requests of p78-captune's prefix only (the first PREFIX requests of
the stream; the stored lists are 500 deep, L = 1250). DiskANN at the cell's tuned search list and
beam, every distinct request of the stream searched at max(L, 1000) with 1000 results; answers stay the k = 10 file's. Writes
results/backends/<cell>-r1000/diskann.npz. Labels only, no replay: it reads the disk but is not timed, so it must not overlap a
timed job on the instance."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p77-r1000-labels"
PREFIX = 21000
PY_ANN = os.environ.get("RECAL_PY_ANN", ".venv-ann/bin/python")
R = 1000
CELLS = {"triviaqa": [("triviaqa-ip-0.99", 0.01), ("triviaqa-ip-0.6", 0.01)], "laion": [], "spacev": [], "medrag": []}


def cells(dataset):
    return CELLS[dataset]


def labels_dir(cell):
    """Dry runs write to a separate folder so the real labels are never taken from a trimmed build."""
    return f"{common.RES}/backends/{cell}-r{R}-p{PREFIX}" + ("-dry" if common.DRY else "")


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    out = labels_dir(cell)
    cmd = f"PYTHONPATH=. {PY_ANN} simulations/approximate_hits/deep_labels.py --workload {cell} --R {R} --out {out}"
    cmd += f" --limit {common.DRY_QUERIES if common.DRY else PREFIX}"
    return [(f"{cell}_labels", cmd, f"{out}/diskann.npz", [f"{out}/diskann.json"])]


def expected(dataset, cell, budget):
    return [f"{cell}_labels/{f}" for f in ("DONE", "diskann.json")]
