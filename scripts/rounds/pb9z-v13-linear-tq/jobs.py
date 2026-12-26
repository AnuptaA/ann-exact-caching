"""pb9z-v13-linear-tq: pb7zc5-v13-linear for the second TriviaQA instance, under a name that sorts after pb9 there.
The linear hit model against the logistic final, on the v13 core. Final-v6 headline settings (the deep-list rule's R
and max_ball_k; SPACEV Zipf 0.6 on the r128 labels, as p94c) with model=linear at each decision cell (LAION, SPACEV Zipf 0.6 and 0.99, TriviaQA Zipf 0.6 and 0.99 at 1%, MedRAG at
0.1%), seed 0. The logistic side is the v13 headline rounds. Untimed."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import intruder_rule
import v6rounds

RUN = "pb9z-v13-linear-tq"
SEEDS = (0,)
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_") + "_pc4", Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _module("r04-deeplist")


def cells(dataset):
    return DEEP.cells(dataset)


def run_name(cell, seed):
    return f"{cell}_linear_s{seed}"


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in SEEDS:
        name = run_name(cell, seed)
        sets = common.v6_sets(cell, budget, common.RUNS / RUN / dataset / name, threads=threads, seed=seed,
                             variant=DEEP.variant(dataset))
        out.append((name, intruder_rule.headline_labels(v6rounds.to_v6(sets, cell), cell) + ["model=linear"]))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, s)}/{f}" for s in SEEDS for f in FILES]
