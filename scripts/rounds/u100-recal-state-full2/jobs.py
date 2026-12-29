"""u100-recal-state-full2: second shrink of the u098-recal-state-full cells that ended over M.

A cell whose seeds' charged bytes plus complete state exceeded M in u098 is rerun for all its seeds with one budget: its u098
budget minus the largest excess over the seeds, minus MARGIN x M. Cells within M are not rerun. Only the budget and out
arguments change."""
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "u100-recal-state-full2"
FIRST_ROUND = "u098-recal-state-full"
STOP_ON_FAILURE = False
HERE = f"scripts/rounds/{RUN}"
MARGIN = 0.005

spec = importlib.util.spec_from_file_location("u100_base", Path(__file__).parent.parent / FIRST_ROUND / "jobs.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

SEEDS = B.SEEDS
GEOMETRY = B.GEOMETRY
CELL_STATE = B.CELL_STATE
SOURCES = B.SOURCES
DATASET_OF = B.DATASET_OF
complete_state = B.complete_state
charged_bytes = B.charged_bytes
FIRST_RUNS = Path(os.environ.get("RECAL_FIRST_RUNS", "/data/runs/final"))


def first_run(dataset, name):
    path = FIRST_RUNS / FIRST_ROUND / dataset / name / "ogreedy.json"
    return json.loads(path.read_text()) if path.exists() else None


def cell_excess(dataset, cell, budget):
    """Largest over the seeds of charged bytes + complete state - M in the u098 runs; None when a run is missing."""
    n_db, vec_bytes = GEOMETRY[dataset]
    worst = None
    for seed in SEEDS:
        run = first_run(dataset, f"{cell}_b{budget:g}_s{seed}")
        if run is None:
            return None
        over = charged_bytes(run) + complete_state(run, vec_bytes)["total"] - budget * n_db * vec_bytes
        worst = over if worst is None else max(worst, over)
    return worst


def second_budget(dataset, cell, budget, excess):
    n_db, vec_bytes = GEOMETRY[dataset]
    return B.reduced_budget(cell, budget, dataset) - (excess + MARGIN * budget * n_db * vec_bytes) / (n_db * vec_bytes)


def cells(dataset):
    out = []
    for key in B.cells(dataset):
        excess = cell_excess(dataset, *key)
        if excess is None and not common.DRY:
            raise SystemExit(f"{FIRST_ROUND}/{dataset}/{key}: a first-pass run is missing")
        if excess is None or excess > 0:
            out.append(key)
    return out


def jobs(dataset, cell, budget, threads):
    excess = cell_excess(dataset, cell, budget)
    new = second_budget(dataset, cell, budget, excess) if excess is not None else B.reduced_budget(cell, budget, dataset) * 0.9
    out = []
    for name, sets in B.source_module(SOURCES[(cell, budget)]).jobs(dataset, cell, budget, threads):
        sets = [f"budget={new:.9f}" if s.startswith("budget=") else s for s in sets]
        sets = [f"out={common.RUNS / RUN / dataset / name}" if s.startswith("out=") else s for s in sets]
        out.append((name, sets))
    return out


def report_step(dataset, cell, budget):
    out = common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_report" / "report.json"
    cmd = f"{common.PY} {HERE}/report.py --dataset {dataset} --cell {cell} --budget {budget:g} --out {out}"
    return (f"{cell}_b{budget:g}_report", cmd, str(out), [])


def post(dataset, cell, budget, threads):
    return [report_step(dataset, cell, budget)]


def expected(dataset, cell, budget):
    names = [name for name, _ in jobs(dataset, cell, budget, 1)]
    return [f"{n}/ogreedy.json" for n in names] + [f"{cell}_b{budget:g}_report/report.json"]
