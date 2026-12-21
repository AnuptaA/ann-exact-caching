"""r10-seed2: TriviaQA Zipf 0.99, seed 2, own 4-bit codes (f 0.85) and DiskANN PQ shells (f 0.99), final preset, R = 100,
K'max 50, DiskANN labels, full streams. Third seed for the windows-below-T comparison of r07/r07b (own) and r09 (PQ)."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r10-seed2"
SEED = 2
ARMS = {"own": ["core_shell_code=sq", "f=0.85"], "pq": []}


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _module("r04-deeplist")


def cells(dataset):
    return [c for c in DEEP.cells(dataset) if c[0] == "triviaqa-ip-0.99"]


def jobs(dataset, cell, budget, threads):
    out = []
    for arm, extra in ARMS.items():
        name = f"{cell}_R100_{arm}_s{SEED}"
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=SEED,
                                variant=DEEP.variant(dataset))
        out.append((name, ["preset=final"] + sets + ["R=100", "max_ball_k=50"] + extra))
    return out
