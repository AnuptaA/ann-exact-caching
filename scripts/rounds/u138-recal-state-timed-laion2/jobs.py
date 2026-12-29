"""u138-recal-state-timed-laion2: LAION 0.3% timed rerun after the DiskANN reference of u125 was 6.6% off.

DiskANN alone is re-timed again (the second re-time must agree with u125's within 3%), then the equal-memory node cache at 0.3%
is timed, then ReCal at the reduced budget with misses charged the new DiskANN deep-query latency, so all three are measured in
the same state of the machine. ReCal's command is pa8-v6-latency's except for the budget."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "u138-recal-state-timed-laion2"
FIRST = "u125-recal-state-timed-laion"
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
CELL = "rc-diffusiondb"
TUNE_BUDGET = 0.003
REDUCED_BUDGET = 0.002779721


def _load_pa8():
    path = Path(__file__).parent.parent / "pa8-v6-latency" / "jobs.py"
    spec = importlib.util.spec_from_file_location("pa8_u138", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.P01.RUN = RUN
    return mod


PA8 = _load_pa8()
P01 = PA8.P01


def cells(dataset):
    return [(CELL, TUNE_BUDGET)] if dataset == "laion" else []


def jobs(dataset, cell, budget, threads):
    return []


def first_base(dataset):
    """u125's re-timed DiskANN alone; a dry run measures its own."""
    return (P01.root(dataset) if common.DRY else common.RUNS / FIRST / dataset) / f"{CELL}_base_ref"


def post(dataset, cell, budget, threads):
    steps = []
    check = PA8.check_path(dataset, CELL)
    if common.DRY:
        steps += [P01.check_step(dataset, CELL), (f"{CELL}_base_ref", *P01.point_step(dataset, f"{CELL}_base_ref", CELL, None)[1:])]
    out = P01.root(dataset) / f"{CELL}_base_ref2"
    args = ["point", "--cell", CELL, "--out", out, "--check", check]
    steps.append((f"{CELL}_base_ref2", P01.drv(*args), str(out / "throughput.json"), []))
    agree = P01.root(dataset) / f"{CELL}_agree" / "reference.json"
    cmd = f"{common.PY} {HERE}/reference.py {first_base(dataset)} {out} {agree} {'report' if common.DRY else 'enforce'}"
    steps.append((f"{CELL}_agree", cmd, str(agree), []))
    steps.append(P01.point_step(dataset, f"{CELL}_b{budget:g}_node", CELL, budget, 0.0))
    base_lat = out / P01.DEEP_LAT
    steps.append(PA8.ours_step(dataset, f"{CELL}_b{budget:g}_ours", CELL, REDUCED_BUDGET, base_lat, threads, budget))
    return steps


def expected(dataset, cell, budget):
    return ([f"{CELL}_base_ref2/{f}" for f in ("throughput.json", "DONE")] + [f"{CELL}_agree/reference.json"]
            + [f"{CELL}_b{budget:g}_node/{f}" for f in P01.POINT_FILES]
            + [f"{cell}_b{budget:g}_ours/{f}" for f in ("ogreedy.json", "DONE")])
