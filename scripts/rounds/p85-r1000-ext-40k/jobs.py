"""p85-r1000-ext-40k: extends the R = 1000 deep-list labels of p82-r1000-labels (first 21,000 requests) to the first 40,000
requests. Only the requests not yet searched are searched; the 21,000 labels and the 500-deep lists are not modified. Writes
results/backends/<cell>-r1000-p40000/diskann.npz. Reads the disk, not timed, nothing timed may run alongside."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p85-r1000-ext-40k"
PREFIX = 40000


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASE = load("p82-r1000-labels")
PY_ANN = BASE.PY_ANN
R = BASE.R
CELLS = BASE.CELLS


def cells(dataset):
    return CELLS[dataset]


def labels_dir(cell):
    return f"{common.RES}/backends/{cell}-r{R}-p{PREFIX}" + ("-dry" if common.DRY else "")


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    out = labels_dir(cell)
    cmd = f"PYTHONPATH=. {PY_ANN} simulations/approximate_hits/deep_labels.py --workload {cell} --R {R} --out {out}"
    cmd += f" --extend {BASE.labels_dir(cell)} --limit {2 * common.DRY_QUERIES if common.DRY else PREFIX}"
    return [(f"{cell}_labels", cmd, f"{out}/diskann.npz", [f"{out}/diskann.json"])]


def expected(dataset, cell, budget):
    return [f"{cell}_labels/{f}" for f in ("DONE", "diskann.json")]
