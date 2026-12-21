"""r08a-lancepq-build: one PQ per dataset with LanceDB's IVF_PQ settings (lance_pq.py), written in DiskANN's file format under
results/backends/<dataset family>-lancepq for r08b-lancepq. No simulator runs."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r08a-lancepq-build"


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TUNE = _module("r01a-tune")


def pq_dir(cell):
    return f"{common.RES}/backends/{common.family(cell)}-lancepq"


def cells(dataset):
    return TUNE.CELLS[dataset][:1]


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    out = pq_dir(cell)
    cmd = f"{common.PY} simulations/approximate_hits/lance_pq.py --cell {cell} --out {out} --res {common.RES}"
    return [(f"lancepq_{common.family(cell)}", cmd, f"{out}/ann_pq_compressed.bin", [f"{out}/lance_pq.json"])]
