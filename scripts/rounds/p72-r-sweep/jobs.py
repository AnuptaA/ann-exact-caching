"""p72-r-sweep: ReCal hit rate against the deep-list length R, final preset, full streams, seed 0, DiskANN labels, hit rate only.

R runs over 128, 250 and 500 on the TriviaQA cells (stored answer lists are 500 deep) and over 128 on LAION (stored lists are 128
deep, so R = 250 needs new labels and is not run here). R = 100 is p02-headline seed 0. The two arms that p40b-decomp-jd
already ran (TriviaQA 0.99 at 10% with R = 500, LAION at 10% with R = 128) are not run again; LAION runs only 1%.
The tuned search list core_ef1 of the final accounting variant is reused. ef1check tunes it again on the cold-start state built at
R = 500 (new files with an _R500 tag, the existing tuning is not touched) to show whether R moves it."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p72-r-sweep"
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
R_VALUES = {"triviaqa": (128, 250, 500), "laion": (128,)}
CELLS = {
    "triviaqa": [("triviaqa-ip-0.6", 0.01), ("triviaqa-ip-0.6", 0.1), ("triviaqa-ip-0.99", 0.01), ("triviaqa-ip-0.99", 0.1)],
    "laion": [("rc-diffusiondb", 0.01)],
    "spacev": [],
    "medrag": [],
}
DONE_IN_P40B = {("triviaqa-ip-0.99", 0.1, 500)}
CHECK_R = 500
CHECK_TAG = f"R{CHECK_R}"


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = load("r04-deeplist")
TUNE = DEEP.TUNE


def cells(dataset):
    return CELLS[dataset]


def r_values(dataset, cell, budget):
    return [r for r in R_VALUES.get(dataset, ()) if (cell, budget, r) not in DONE_IN_P40B]


def run_name(cell, budget, r):
    return f"{cell}_b{budget:g}_R{r}_s0"


def check_variant(dataset):
    return f"{DEEP.variant(dataset)}_{CHECK_TAG}"


def check_enabled(dataset):
    return dataset == "triviaqa"


def r_sets(r):
    return [f"R={r}", f"max_ball_k={DEEP.max_ball_k(r)}"]


def jobs(dataset, cell, budget, threads):
    out = []
    for r in r_values(dataset, cell, budget):
        name = run_name(cell, budget, r)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=0,
                                variant=DEEP.variant(dataset))
        out.append((name, ["preset=final"] + sets + r_sets(r)))
    if check_enabled(dataset) and not tuned_check(dataset, cell, budget):
        variant = check_variant(dataset)
        name = f"state_{cell}_b{budget:g}_{variant}"
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, TUNE.COLD_START_QUERIES, threads, design_ef1=True)
        sets += TUNE.accounting_sets(16, "float32") + r_sets(CHECK_R) + [f"save_state={common.state_file(cell, budget, variant)}"]
        out.append((name, sets))
    return out


def tuned_check(dataset, cell, budget):
    return (common.REPO / common.tuning_file(cell, budget, check_variant(dataset))).exists()


def post(dataset, cell, budget, threads):
    if not check_enabled(dataset) or tuned_check(dataset, cell, budget):
        return []
    variant = check_variant(dataset)
    tuning = common.tuning_file(cell, budget, variant)
    cmd = (f"{common.PY} simulations/approximate_hits/tune_core.py --workload {cell} --budget {budget:g} --threads {threads} "
           f"--graph-m 16 --state {common.state_file(cell, budget, variant)} --out {tuning}")
    return [(f"tune_{cell}_b{budget:g}_{variant}", cmd, tuning, [tuning])]


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget, r)}/{f}" for r in r_values(dataset, cell, budget) for f in FILES]
