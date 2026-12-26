"""pbcd1-recal-state-budget2: second shrink of the pbc8b-recal-state-budget runs.

Same cells, seeds and settings as pbc8b. Each seed's budget is its pbc8b reduced budget minus the bytes by which charged
bytes plus state exceeded M, plus a margin of MARGIN x budget for the state growing as the budget shrinks. Seeds already
within M keep their pbc8b budget. Only the budget and out arguments change."""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "pbcd1-recal-state-budget2"
STOP_ON_FAILURE = False
HERE = f"scripts/rounds/{RUN}"
MARGIN = 0.005

spec = importlib.util.spec_from_file_location("pbcd1_base", Path(__file__).parent.parent / "pbc8b-recal-state-budget" / "jobs.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

SEEDS = B.SEEDS
GEOMETRY = B.GEOMETRY
SOURCES = B.SOURCES
DATASET_OF = B.DATASET_OF
cells = B.cells
design_state = B.design_state
charged_bytes = B.charged_bytes
source_run = B.source_run


def first_run(dataset, name):
    return B.ORIG_RUNS / B.RUN / dataset / name / "ogreedy.json"


def second_budget(budget, run_json, dataset):
    """Budget argument for the second iteration, from the first iteration's run."""
    n_db, vec_bytes = GEOMETRY[dataset]
    first = next(e["aux"]["budget_vec"] for e in run_json["og_log"] if e.get("aux") and "budget_vec" in e["aux"]) / n_db
    over = charged_bytes(run_json) + design_state(run_json, vec_bytes)["total"] - budget * n_db * vec_bytes
    if over <= 0:
        return first
    return first - over / (n_db * vec_bytes) - MARGIN * budget


def jobs(dataset, cell, budget, threads):
    src = B.source_module(SOURCES[(cell, budget)])
    out = []
    for name, sets in src.jobs(dataset, cell, budget, threads):
        if int(name.rsplit("_s", 1)[1]) not in SEEDS:
            continue
        path = first_run(dataset, name)
        if path.exists():
            new = second_budget(budget, json.loads(path.read_text()), dataset)
        elif common.DRY:
            new = budget * 0.65
        else:
            raise SystemExit(f"{path}: the first iteration run is missing")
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
