"""r02-shells: how many best-fitting balls the intruder count covers: 30, 100 or every shell (10 balls is the v9 setting and
the r01 choice: those runs are r01b's). Full streams, seeds 0 and 1, on the r01 choice (bytes accounting, native pool, data-graph
M 16, the search list tuned for it in r01a; the scope does not change the graph over the cached vectors). After the runs, one
timed run per cell and arm (seed 0, one request at a time, nothing else running) for the per-request decision time."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r02-shells"
SEEDS = (0, 1)
GRAPH_M = 16
ARMS = {"balls10": ["shell_scope=balls", "shell_balls=10"], "balls30": ["shell_scope=balls", "shell_balls=30"],
        "balls100": ["shell_scope=balls", "shell_balls=100"], "all": ["shell_scope=all"]}
NEW_ARMS = ("balls30", "balls100", "all")      # balls10 is r01b-accounting
TIMING_EVERY = 10


def _tune_module():
    spec = importlib.util.spec_from_file_location("r01a_tune", Path(__file__).parent.parent / "r01a-tune" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TUNE = _tune_module()


def cells(dataset):
    return TUNE.CELLS[dataset]


def variant(dataset):
    """The r01 choice: the native pool at M 16 (float32 is the native type except on SPACEV)."""
    return f"{'native' if dataset in TUNE.NATIVE_DIFFERS else 'f32'}_m{GRAPH_M}"


def pool(dataset):
    return "native" if dataset in TUNE.NATIVE_DIFFERS else "float32"


def run_sets(dataset, cell, budget, run_dir, threads, seed, arm):
    sets = ["preset=v9"] + common.base_sets(cell, budget, run_dir, None, threads, seed=seed, variant=variant(dataset))
    return sets + TUNE.accounting_sets(GRAPH_M, pool(dataset)) + ARMS[arm]


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in SEEDS:
        for arm in NEW_ARMS:
            name = f"{cell}_{arm}_s{seed}"
            out.append((name, run_sets(dataset, cell, budget, common.RUNS / RUN / dataset / name, threads, seed, arm)))
    return out


def lat_file(cell):
    return f"{common.RES}/timing_v6/{cell}/backend_s50_lat.npy"


def post(dataset, cell, budget, threads):
    steps = []
    if not (common.REPO / lat_file(cell)).exists():
        print(f"no DiskANN latency file for {cell}: timed runs skipped", flush=True)
        return steps
    for arm in ARMS:
        name = f"{cell}_{arm}_timed_s0"
        run_dir = common.RUNS / RUN / dataset / name
        sets = run_sets(dataset, cell, budget, run_dir, 8, 0, arm)
        sets += [f"timing_compose={lat_file(cell)}", f"timing_every={TIMING_EVERY}"]
        steps.append((name, common.run_command(sets), str(run_dir / "ogreedy.json"), []))
    return steps
