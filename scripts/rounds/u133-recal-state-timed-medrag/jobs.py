"""u133-recal-state-timed-medrag: ReCal timed on MedRAG at 0.03% and 0.1% (latency) and 0.1% (throughput replay) with the state
kept outside M taken out of the budget.

First DiskANN alone is re-timed in the cell's base point and compared with its p01e-latency timing (more than 3% apart stops
the round). Then the p9zza-latency-v6 ReCal steps run unchanged except for the budget argument; misses are charged the earlier
base deep-query latency. The replay runs none, the equal-memory node cache and ReCal at 0.1% in one invocation."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "u133-recal-state-timed-medrag"
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
CELL = "medrag-ip-100k"
# tune budget -> reduced budget (u098 medrag cells)
BUDGETS = {0.0003: 0.000254754, 0.001: 0.000938021}
REPLAY_BUDGET = 0.001


def _load_p9zza():
    path = Path(__file__).parent.parent / "p9zza-latency-v6" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p9zza_u133", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._M.RUN = RUN
    return mod


SRC = _load_p9zza()
P01 = SRC._M


def cells(dataset):
    return [(CELL, REPLAY_BUDGET)] if dataset == "medrag" else []


def jobs(dataset, cell, budget, threads):
    return []


def own_prerequisites(dataset):
    out = P01.check_path(dataset, CELL)
    args = ["check", "--cell", CELL, "--out", out, "--budget-list", *[f"{b:g}" for b in BUDGETS]]
    return [(f"{CELL}_nodes_check", P01.drv(*args), str(out), []), P01.point_step(dataset, f"{CELL}_base", CELL, None)]


def reference_steps(dataset):
    out = P01.root(dataset) / f"{CELL}_base_ref"
    args = ["point", "--cell", CELL, "--out", out, "--check", P01.check_path(dataset, CELL)]
    point = (f"{CELL}_base_ref", P01.drv(*args), str(out / "throughput.json"), [])
    report = P01.root(dataset) / f"{CELL}_reference" / "reference.json"
    mode = "report" if common.DRY else "enforce"
    cmd = f"{common.PY} {HERE}/reference.py {SRC.old_root(dataset) / f'{CELL}_base'} {out} {report} {mode}"
    return [point, (f"{CELL}_reference", cmd, str(report), [])]


def post(dataset, cell, budget, threads):
    steps = own_prerequisites(dataset) if common.DRY else []
    steps += reference_steps(dataset)
    base_lat = (P01.root(dataset) if common.DRY else SRC.old_root(dataset)) / f"{cell}_base" / P01.DEEP_LAT
    for tune, reduced in BUDGETS.items():
        steps.append(SRC.ours_step(dataset, f"{cell}_b{tune:g}_ours", cell, reduced, base_lat, threads, tune))
    ours = P01.root(dataset) / f"{cell}_b{REPLAY_BUDGET:g}_ours" / "ogreedy.json"
    steps.append(P01.replay_step(dataset, f"{cell}_replay_ours", cell, ["none", f"ours@{REPLAY_BUDGET:g}={ours}"],
                                 node_budgets=[REPLAY_BUDGET]))
    return steps


def expected(dataset, cell, budget):
    files = [f"{CELL}_base_ref/{f}" for f in ("throughput.json", "DONE")] + [f"{CELL}_reference/reference.json"]
    for tune in BUDGETS:
        files += [f"{cell}_b{tune:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
    return files + [f"{cell}_replay_ours/{f}" for f in ("replay.json", "DONE")]
