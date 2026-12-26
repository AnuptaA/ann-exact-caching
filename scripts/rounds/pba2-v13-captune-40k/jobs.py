"""pba2-v13-captune-40k: tune R and max_ball_k per cell on the first part of the stream, as ef1 is tuned. Hit rate only, final preset,
DiskANN labels, untimed, seed 0, max_queries = PREFIX (the first 40,000 requests, as the Aker and QVCache tuning). Rerun of p84-captune-40k on the v13 core under preset final-v6 (c034c67; pb9-v13-captune-40k used preset final and so reproduced p84). Grid: R in 100, 250, 500 and
max_ball_k from the fixed menu 50, 100, 200 (cap < R; R = 100 only with 50). ef1 is the cell's existing tuning in every arm.
R = 250 reads the labels of p73-r250-labels on LAION; TriviaQA labels are 500 deep. Pick on the prefix only; the full-stream
runs of p76-cap-tests and earlier rounds check the pick."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "pba2-v13-captune-40k"
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
PREFIX = 40000
Z06, Z99, LAION = "triviaqa-ip-0.6", "triviaqa-ip-0.99", "rc-diffusiondb"
GRID = [(100, 50)] + [(r, cap) for r in (250, 500) for cap in (50, 100, 200)]
CELLS = {"triviaqa": [(Z06, 0.01), (Z06, 0.1), (Z99, 0.01), (Z99, 0.1)], "laion": [(LAION, 0.01), (LAION, 0.1)],
         "spacev": [], "medrag": []}


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = load("r04-deeplist")
LABELS = load("p73-r250-labels")


def cells(dataset):
    return CELLS[dataset]


def grid(dataset):
    return [(r, cap) for r, cap in GRID if dataset != "laion" or r <= 250]


def run_name(cell, budget, r, cap):
    return f"{cell}_b{budget:g}_R{r}_mbk{cap}_p{PREFIX}_s0"


def jobs(dataset, cell, budget, threads):
    out = []
    for r, cap in grid(dataset):
        name = run_name(cell, budget, r, cap)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, PREFIX, threads, seed=0,
                                variant=DEEP.variant(dataset))
        sets += [f"R={r}", f"max_ball_k={cap}"]
        if dataset == "laion" and r >= 250:
            sets.append(f"backend_file={LABELS.labels_dir(cell)}/diskann.npz")
        out.append((name, [f"preset={common.PRESET_V6}"] + sets))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget, r, cap)}/{f}" for r, cap in grid(dataset) for f in FILES]
