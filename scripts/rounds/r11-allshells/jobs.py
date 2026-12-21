"""r11-allshells: intruder count over every shell sample against the 30 best-fitting balls, final preset (PQ shells, R = 100,
K'max 50, DiskANN labels), seed 0, full streams, LAION and SPACEV Zipf 0.6. Each run is timed (one request at a time, nothing else
running), so it also gives the accuracy and the PQ-shell decision time."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r11-allshells"
ARMS = {"balls30": ["shell_scope=balls", "shell_balls=30"], "all": ["shell_scope=all"]}
TIMING_EVERY = 10
KEEP = ("rc-diffusiondb", "spacev-aker-0.6")


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _module("r04-deeplist")


def cells(dataset):
    return [c for c in DEEP.cells(dataset) if c[0] in KEEP]


def jobs(dataset, cell, budget, threads):
    return []


def lat_file(cell):
    return f"{common.RES}/timing_v6/{cell}/backend_s50_lat.npy"


def post(dataset, cell, budget, threads):
    steps = []
    if not (common.REPO / lat_file(cell)).exists():
        print(f"no DiskANN latency file for {cell}: timed runs skipped", flush=True)
        return steps
    for arm, extra in ARMS.items():
        name = f"{cell}_{arm}_timed_s0"
        run_dir = common.RUNS / RUN / dataset / name
        sets = common.base_sets(cell, budget, run_dir, None, 8, seed=0, variant=DEEP.variant(dataset))
        sets += ["R=100", "max_ball_k=50", f"timing_compose={lat_file(cell)}", f"timing_every={TIMING_EVERY}"] + extra
        steps.append((name, common.run_command(["preset=final"] + sets), str(run_dir / "ogreedy.json"), []))
    return steps
