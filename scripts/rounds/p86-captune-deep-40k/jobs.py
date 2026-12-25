"""p86-captune-deep-40k: p84-captune-40k's prefix tuning for the deep lists of p85-r1000-ext-40k: R = 750 and 1000 (TriviaQA, L = 1250, so
a deep query costs the same reads as a normal one), max_ball_k from 50, 100, 200 and 500 (cap 500 only here, since it needs R > 500).
Same prefix, seed 0, ef1 as p84-captune-40k. The lists of R = 750 are the first 750 columns of the R = 1000 labels."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import importlib.util


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TUNE = load("p84-captune-40k")
DEEP = TUNE.DEEP
LABELS = load("p85-r1000-ext-40k")
RUN = "p86-captune-deep-40k"
FILES = TUNE.FILES
GRID = [(r, cap) for r in (750, 1000) for cap in (50, 100, 200, 500)]
CELLS = {"triviaqa": LABELS.CELLS["triviaqa"], "laion": [], "spacev": [], "medrag": []}


def cells(dataset):
    return CELLS[dataset]


def run_name(cell, budget, r, cap):
    return TUNE.run_name(cell, budget, r, cap)


def jobs(dataset, cell, budget, threads):
    out = []
    for r, cap in GRID:
        name = run_name(cell, budget, r, cap)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, TUNE.PREFIX, threads, seed=0,
                                variant=DEEP.variant(dataset))
        sets += [f"R={r}", f"max_ball_k={cap}", f"backend_file={LABELS.labels_dir(cell)}/diskann.npz"]
        out.append((name, ["preset=final"] + sets))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget, r, cap)}/{f}" for r, cap in GRID for f in FILES]
