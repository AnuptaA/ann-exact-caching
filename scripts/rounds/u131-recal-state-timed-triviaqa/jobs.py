"""u131-recal-state-timed-triviaqa: ReCal timed at TriviaQA Zipf 0.6, 0.3%, with the state kept outside M taken out of the budget.

First DiskANN alone is re-timed in the cell's base point and compared with its p01e-latency timing (more than 3% apart stops
the round). Then the p9zj-newbudgets-v6-tq ReCal step runs unchanged except for the budget argument; misses are charged the
earlier base deep-query latency."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "u131-recal-state-timed-triviaqa"
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
CELL = "triviaqa-ip-0.6"
TUNE_BUDGET = 0.003
REDUCED_BUDGET = 0.002820093


def _load_p9zj():
    path = Path(__file__).parent.parent / "p9zj-newbudgets-v6-tq" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p9zj_u131", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.P01.RUN = RUN
    return mod


SRC = _load_p9zj()
P01 = SRC.P01


def old_root(dataset):
    """Where DiskANN alone and the node check are read: p01e-latency's results; a dry run uses its own."""
    return P01.root(dataset) if common.DRY else common.RUNS / "p01e-latency" / dataset


def check_path(dataset, cell):
    return old_root(dataset) / f"{cell}_nodes_check" / "nodes_check.json"


def cells(dataset):
    return [(CELL, TUNE_BUDGET)] if dataset == "triviaqa" else []


def jobs(dataset, cell, budget, threads):
    return []


def own_prerequisites(dataset):
    out = P01.check_path(dataset, CELL)
    args = ["check", "--cell", CELL, "--out", out, "--budget-list", f"{TUNE_BUDGET:g}"]
    return [(f"{CELL}_nodes_check", P01.drv(*args), str(out), []), P01.point_step(dataset, f"{CELL}_base", CELL, None)]


def reference_steps(dataset):
    out = P01.root(dataset) / f"{CELL}_base_ref"
    args = ["point", "--cell", CELL, "--out", out, "--check", check_path(dataset, CELL)]
    point = (f"{CELL}_base_ref", P01.drv(*args), str(out / "throughput.json"), [])
    report = P01.root(dataset) / f"{CELL}_reference" / "reference.json"
    mode = "report" if common.DRY else "enforce"
    cmd = f"{common.PY} {HERE}/reference.py {old_root(dataset) / f'{CELL}_base'} {out} {report} {mode}"
    return [point, (f"{CELL}_reference", cmd, str(report), [])]


def post(dataset, cell, budget, threads):
    steps = own_prerequisites(dataset) if common.DRY else []
    steps += reference_steps(dataset)
    base_lat = old_root(dataset) / f"{cell}_base" / P01.DEEP_LAT
    steps.append(P01.ours_step(dataset, f"{cell}_b{budget:g}_ours", cell, REDUCED_BUDGET, base_lat, threads, budget))
    return steps


def expected(dataset, cell, budget):
    return [f"{CELL}_base_ref/{f}" for f in ("throughput.json", "DONE")] + [
        f"{CELL}_reference/reference.json",
        f"{cell}_b{budget:g}_ours/ogreedy.json",
        f"{cell}_b{budget:g}_ours/DONE",
    ]
