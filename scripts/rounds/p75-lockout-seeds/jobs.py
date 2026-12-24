"""p75-lockout-seeds: TriviaQA Zipf 0.6 and 0.99, hit rate only, final preset, full streams, DiskANN labels, untimed.
Why does Zipf 0.6 at 10% fall from R = 250 to R = 500 in p72-r-sweep? Seed 0 reruns of R = 500 with the ef1 that the R = 500
re-tune of p72-r-sweep chose (Zipf 0.6: 1% ef1 128, 10% ef1 64), and seeds 1 and 2 at R = 250 (the existing ef1) and R = 500 (ef1 64)
for both 10% cells. Every batch entry of ogreedy.json carries cutoff_diag, debt and aim (the p66 logging, on by default)."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p75-lockout-seeds"
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
Z06, Z99 = "triviaqa-ip-0.6", "triviaqa-ip-0.99"
# (cell, budget, R, ef1 or None for the existing tuning, seeds)
ARMS = [
    (Z06, 0.01, 500, 128, (0,)),
    (Z06, 0.1, 500, 64, (0, 1, 2)),
    (Z06, 0.1, 250, None, (1, 2)),
    (Z99, 0.1, 500, 64, (1, 2)),
    (Z99, 0.1, 250, None, (1, 2)),
]
CELLS = {"triviaqa": [(Z06, 0.01), (Z06, 0.1), (Z99, 0.1)], "laion": [], "spacev": [], "medrag": []}


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = load("r04-deeplist")


def cells(dataset):
    return CELLS[dataset]


def run_name(cell, budget, r, ef1, seed):
    tag = f"_ef{ef1}" if ef1 else ""
    return f"{cell}_b{budget:g}_R{r}{tag}_s{seed}"


def arms(cell, budget):
    return [(r, ef1, seed) for c, b, r, ef1, seeds in ARMS if (c, b) == (cell, budget) for seed in seeds]


def jobs(dataset, cell, budget, threads):
    out = []
    for r, ef1, seed in arms(cell, budget):
        name = run_name(cell, budget, r, ef1, seed)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                variant=DEEP.variant(dataset))
        sets += [f"R={r}", f"max_ball_k={DEEP.max_ball_k(r)}"]
        if ef1:
            sets.append(f"core_ef1={ef1}")
        out.append((name, ["preset=final"] + sets))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget, r, ef1, seed)}/{f}" for r, ef1, seed in arms(cell, budget) for f in FILES]
