"""f03a-k100prep: what the k = 100 runs of f03-vark need, per cell (SPACEV 0.99, TriviaQA 0.6, MedRAG): DiskANN's answers at the
search list tuned for recall@100 (k_backend.py -> backends/<cell>-k100), a cold-start state at k = 100, and the tuned core_ef1
(tune_core.py). Each step is skipped when its output exists, so cells whose k = 100 backend is already on the instance only
tune. k_backend needs the disk to itself and the DiskANN environment (RECAL_PY_ANN, default .venv-ann/bin/python)."""
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "f03a-k100prep"
PY_ANN = os.environ.get("RECAL_PY_ANN", ".venv-ann/bin/python")
COLD_START_QUERIES = 21000
GRAPH_M = 16


def _vark():
    spec = importlib.util.spec_from_file_location("f03_vark", Path(__file__).parent.parent / "f03-vark" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VARK = _vark()


def cells(dataset):
    return VARK.cells(dataset)


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    var = VARK.variant(dataset, 100)
    npz = f"{common.RES}/backends/{cell}-k100/diskann.npz"
    state = common.state_file(cell, budget, var)
    tuning = common.tuning_file(cell, budget, var)
    run_dir = common.RUNS / RUN / dataset / f"{cell}_state"
    sets = common.base_sets(cell, budget, run_dir, COLD_START_QUERIES, threads, variant=VARK.DEEP.variant(dataset))
    sets += VARK.k_sets(100, cell) + VARK.label_sets(cell, 100) + [f"save_state={state}"]
    cold = f"mkdir -p {run_dir} {Path(state).parent} && {common.run_command(['preset=final'] + sets)}"
    backend = f"PYTHONPATH=. {PY_ANN} simulations/approximate_hits/k_backend.py --workload {cell} --k 100"
    tune = (f"{common.PY} simulations/approximate_hits/tune_core.py --workload {cell}@k100 --budget {budget:g} "
            f"--threads {threads} --graph-m {GRAPH_M} --state {state} --out {tuning}")
    return [(f"{cell}_kbackend", backend, npz, [f"{common.RES}/backends/{cell}-k100/diskann.json"]),
            (f"{cell}_state", cold, state, []),
            (f"{cell}_tune", tune, tuning, [tuning])]


def expected(dataset, cell, budget):
    var = VARK.variant(dataset, 100)
    tuning = Path(common.tuning_file(cell, budget, var)).name
    return [f"{cell}_kbackend/DONE", f"{cell}_kbackend/diskann.json", f"{cell}_state/DONE", f"{cell}_tune/DONE",
            f"{cell}_tune/{tuning}"]
