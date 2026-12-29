"""u141-recal-state-timed-medrag2: u133 again after its DiskANN reference was 10.2% off.

DiskANN alone is re-timed again (it must agree with u133's re-time within 3%), then the equal-memory node cache at 0.03% and
0.1%, then ReCal at the reduced budgets with misses charged the new DiskANN deep-query latency, then the replay (none, node
cache, ReCal at 0.1%): all measured in the same state of the machine."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "u141-recal-state-timed-medrag2"
STOP_ON_FAILURE = True
FIRST = "u133-recal-state-timed-medrag"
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


def post(dataset, cell, budget, threads):
    steps = []
    check = P01.check_path(dataset, CELL)
    if common.DRY:
        steps += own_prerequisites(dataset)
    first = (P01.root(dataset) if common.DRY else common.RUNS / FIRST / dataset) / f"{CELL}_base"
    first = first.with_name(f"{CELL}_base" if common.DRY else f"{CELL}_base_ref")
    out = P01.root(dataset) / f"{CELL}_base_ref2"
    args = ["point", "--cell", CELL, "--out", out, "--check", check]
    steps.append((f"{CELL}_base_ref2", P01.drv(*args), str(out / "throughput.json"), []))
    agree = P01.root(dataset) / f"{CELL}_agree" / "reference.json"
    mode = "report" if common.DRY else "enforce"
    steps.append((f"{CELL}_agree", f"{common.PY} {HERE}/reference.py {first} {out} {agree} {mode}", str(agree), []))
    for tune in BUDGETS:
        steps.append(P01.point_step(dataset, f"{CELL}_b{tune:g}_node", CELL, tune, 0.0))
    base_lat = out / P01.DEEP_LAT
    for tune, reduced in BUDGETS.items():
        steps.append(SRC.ours_step(dataset, f"{CELL}_b{tune:g}_ours", CELL, reduced, base_lat, threads, tune))
    ours = P01.root(dataset) / f"{CELL}_b{REPLAY_BUDGET:g}_ours" / "ogreedy.json"
    steps.append(P01.replay_step(dataset, f"{CELL}_replay_ours", CELL, ["none", f"ours@{REPLAY_BUDGET:g}={ours}"],
                                 node_budgets=[REPLAY_BUDGET]))
    return steps


def expected(dataset, cell, budget):
    files = [f"{CELL}_base_ref2/{f}" for f in ("throughput.json", "DONE")] + [f"{CELL}_agree/reference.json"]
    for tune in BUDGETS:
        files += [f"{cell}_b{tune:g}_node/{f}" for f in P01.POINT_FILES]
        files += [f"{cell}_b{tune:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
    return files + [f"{cell}_replay_ours/{f}" for f in ("replay.json", "DONE")]
