"""pba1-v13-captests: p76-cap-tests rerun on the v13 core under preset final-v6 (c034c67; pb8-v13-captests used preset final and so reproduced p76), with the runs it was compared against (R = 100 headline setting,
the rule setting at R = 250), which also predate v13. R and max_ball_k told apart. Hit rate only, final preset, full streams, DiskANN labels, untimed.
R = 250 and R = 500 reran with a max_ball_k other than r04-deeplist's rule (largest menu size below R, 500 at R >= 500).
Ball sizes come from the fixed menu 10, 20, 50, 100, 200, 500 and max_ball_k only filters it, so only distinct caps run:
R = 500 at 200 and 50 (rule: 500), R = 250 at 100 and 50 (rule: 200). Everything else is the setting of the run compared with
(TriviaQA: existing tuning, p75 ef1 64 for Zipf 0.6 at R = 500; LAION: R = 250 labels of p73-r250-labels). LAION also gets
seeds 1 and 2 at R = 250 with the rule's cap 200, 1% and 10%."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "pba1-v13-captests"
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
Z06, Z99, LAION = "triviaqa-ip-0.6", "triviaqa-ip-0.99", "rc-diffusiondb"
# (cell, budget, R, max_ball_k, ef1 or None for the existing tuning, seeds)
ARMS = [
    (Z06, 0.1, 500, 200, 64, (0,)),
    (Z06, 0.1, 250, 100, None, (0,)),
    (Z06, 0.1, 250, 50, None, (0,)),
    (Z99, 0.1, 500, 200, None, (0,)),
    (Z99, 0.1, 500, 50, None, (0,)),
    (Z99, 0.1, 250, 100, None, (0,)),
    (LAION, 0.1, 250, 100, None, (0,)),
    (LAION, 0.1, 250, 50, None, (0,)),
    (LAION, 0.01, 250, 200, None, (1, 2)),
    (LAION, 0.1, 250, 200, None, (1, 2)),
    # comparison runs, seed 0: headline R = 100 (cap 50), rule at R = 250 (cap 200) and R = 500 (cap 500)
    (Z06, 0.1, 100, 50, None, (0,)),
    (Z06, 0.1, 250, 200, None, (0,)),
    (Z99, 0.1, 100, 50, None, (0,)),
    (Z99, 0.1, 250, 200, None, (0,)),
    (LAION, 0.01, 100, 50, None, (0,)),
    (LAION, 0.01, 250, 200, None, (0,)),
    (LAION, 0.1, 100, 50, None, (0,)),
    (LAION, 0.1, 250, 200, None, (0,)),
]
CELLS = {"triviaqa": [(Z06, 0.1), (Z99, 0.1)], "laion": [(LAION, 0.01), (LAION, 0.1)], "spacev": [], "medrag": []}


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = load("r04-deeplist")
LABELS = load("p73-r250-labels")


def cells(dataset):
    return CELLS[dataset]


def run_name(cell, budget, r, cap, ef1, seed):
    tag = f"_ef{ef1}" if ef1 else ""
    return f"{cell}_b{budget:g}_R{r}_mbk{cap}{tag}_s{seed}"


def arms(cell, budget):
    return [(r, cap, ef1, seed) for c, b, r, cap, ef1, seeds in ARMS if (c, b) == (cell, budget) for seed in seeds]


def jobs(dataset, cell, budget, threads):
    out = []
    for r, cap, ef1, seed in arms(cell, budget):
        name = run_name(cell, budget, r, cap, ef1, seed)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                variant=DEEP.variant(dataset))
        if r != 100:
            sets += [f"R={r}", f"max_ball_k={cap}"]
        if ef1:
            sets.append(f"core_ef1={ef1}")
        if dataset == "laion" and r != 100:
            sets.append(f"backend_file={LABELS.labels_dir(cell)}/diskann.npz")
        out.append((name, [f"preset={common.PRESET_V6}"] + sets))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget, r, cap, ef1, seed)}/{f}" for r, cap, ef1, seed in arms(cell, budget) for f in FILES]
