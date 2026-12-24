"""p74-r250-runs: ReCal hit rate on LAION at R = 250, 1% and 10%, final preset, full stream, seed 0, with the R = 250 labels of
p73-r250-labels. Everything else is the p02-headline setting (the tuned core_ef1 of the final accounting variant is reused).
Hit rate only, untimed. R = 100 is p02-headline, R = 128 is p72-r-sweep (1%) and p40b-decomp-jd (10%)."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p74-r250-runs"
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
R = 250
CELLS = {"triviaqa": [], "laion": [("rc-diffusiondb", 0.01), ("rc-diffusiondb", 0.1)], "spacev": [], "medrag": []}


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = load("r04-deeplist")
LABELS = load("p73-r250-labels")


def cells(dataset):
    return CELLS[dataset]


def run_name(cell, budget):
    return f"{cell}_b{budget:g}_R{R}_s0"


def jobs(dataset, cell, budget, threads):
    name = run_name(cell, budget)
    sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=0, variant=DEEP.variant(dataset))
    return [(name, ["preset=final"] + sets + [f"R={R}", f"max_ball_k={DEEP.max_ball_k(R)}",
                                              f"backend_file={LABELS.labels_dir(cell)}/diskann.npz"])]


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget)}/{f}" for f in FILES]
