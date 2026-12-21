"""r04-deeplist: hit rate against the length R of the deep list asked of the backend on every miss, on the final preset
(30 balls, bytes accounting, native pool, M 16, linear model, min-neff 100), full streams, seed 0, DiskANN labels. R runs over
50, 100, 128, 200 and 500 where the cell's stored answer lists are that deep (SPACEV 100, LAION and MedRAG 128, TriviaQA 500).
The largest ball K'max is the largest menu size below R (R >= 500: 500). The speedup model that combines these hit rates with
the LanceDB depth curves runs on the laptop."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r04-deeplist"
R_VALUES = (50, 100, 128, 200, 500)
LABEL_DEPTH = {"spacev": 100, "triviaqa": 500, "rc-diffusiondb": 128, "medrag-ip-100k": 128}
MENU = (10, 20, 50, 100, 200, 500)


def _tune_module():
    spec = importlib.util.spec_from_file_location("r01a_tune", Path(__file__).parent.parent / "r01a-tune" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TUNE = _tune_module()


def cells(dataset):
    return TUNE.CELLS[dataset]


def max_ball_k(r):
    return 500 if r >= 500 else max(m for m in MENU if m < r)


def r_values(cell):
    return [r for r in R_VALUES if r <= LABEL_DEPTH[common.family(cell)]]


def variant(dataset):
    return f"{'native' if dataset in TUNE.NATIVE_DIFFERS else 'f32'}_m16"


def jobs(dataset, cell, budget, threads):
    out = []
    for r in r_values(cell):
        name = f"{cell}_R{r}_s0"
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=0, variant=variant(dataset))
        out.append((name, ["preset=final"] + sets + [f"R={r}", f"max_ball_k={max_ball_k(r)}"]))
    return out
