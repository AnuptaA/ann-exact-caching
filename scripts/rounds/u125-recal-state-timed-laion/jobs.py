"""u125-recal-state-timed-laion: ReCal timed at LAION 0.3% with the state kept outside M taken out of the budget.

First DiskANN alone is re-timed in the cell's base point and compared with its p01e-latency timing (more than 3% apart stops
the round). Then the pa8-v6-latency ReCal step runs unchanged except for the budget argument; misses are charged the earlier
base deep-query latency."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "u125-recal-state-timed-laion"
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
CELL = "rc-diffusiondb"
TUNE_BUDGET = 0.003
REDUCED_BUDGET = 0.002779721


def _load_pa8():
    path = Path(__file__).parent.parent / "pa8-v6-latency" / "jobs.py"
    spec = importlib.util.spec_from_file_location("pa8_u125", path)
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


def reference_steps(dataset):
    out = P01.root(dataset) / f"{CELL}_base_ref"
    args = ["point", "--cell", CELL, "--out", out, "--check", PA8.check_path(dataset, CELL)]
    point = (f"{CELL}_base_ref", P01.drv(*args), str(out / "throughput.json"), [])
    report = P01.root(dataset) / f"{CELL}_reference" / "reference.json"
    mode = "report" if common.DRY else "enforce"
    cmd = (f"{common.PY} {HERE}/reference.py {PA8.old_root(dataset) / f'{CELL}_base'} {out} {report} {mode}")
    return [point, (f"{CELL}_reference", cmd, str(report), [])]


def post(dataset, cell, budget, threads):
    steps = []
    if common.DRY:
        steps.append(P01.check_step(dataset, cell))
        steps.append(P01.point_step(dataset, f"{cell}_base", cell, None))
    steps += reference_steps(dataset)
    base_lat = PA8.old_root(dataset) / f"{cell}_base" / P01.DEEP_LAT
    steps.append(PA8.ours_step(dataset, f"{cell}_b{budget:g}_ours", cell, REDUCED_BUDGET, base_lat, threads, budget))
    return steps


def expected(dataset, cell, budget):
    return [f"{CELL}_base_ref/{f}" for f in ("throughput.json", "DONE")] + [
        f"{CELL}_reference/reference.json",
        f"{cell}_b{budget:g}_ours/ogreedy.json",
        f"{cell}_b{budget:g}_ours/DONE",
    ]
