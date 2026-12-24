"""p40b-decomp-jd: splits the hit-rate gap to jd's v9 into byte accounting, other design changes and the deep-list length R.

Cells: SPACEV 0.6 at 1% and 10%, LAION 10%, TriviaQA 0.99 at 10%. Seed 0, full streams, DiskANN labels, hit rate only.
  v9acct: the v9 preset (presets.py) charged in bytes (native pool, graph M 16), with v9's R.
  finalr: the final preset with v9's R. Only where v9's R differs from ours (LAION 128, TriviaQA 500).
The final preset at R = 100 is p02-headline seed 0 and is not rerun. v9's R is min(128, stored list depth), 500 on TriviaQA.
The tuned search list core_ef1 of the final accounting variant is reused for both arms."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p40b-decomp-jd"
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
CELLS = {
    "spacev": [("spacev-aker-0.6", 0.01), ("spacev-aker-0.6", 0.1)],
    "triviaqa": [("triviaqa-ip-0.99", 0.1)],
    "laion": [("rc-diffusiondb", 0.1)],
    "medrag": [],
}
ACCOUNTING = ["memory_accounting=bytes", "pool_dtype=native", "graph_m=16", "center_graph_m=16"]


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = load("r04-deeplist")


def v9_r(cell):
    fam = common.family(cell)
    return 500 if fam == "triviaqa" else min(128, DEEP.LABEL_DEPTH[fam])


def cells(dataset):
    return CELLS[dataset]


def run_name(cell, budget, arm):
    return f"{cell}_b{budget:g}_{arm}_s0"


def arms(cell):
    """finalr is skipped where v9's R is ours (SPACEV): it would be p02-headline again."""
    return ["v9acct"] if v9_r(cell) == common.DEEP_R else ["v9acct", "finalr"]


def jobs(dataset, cell, budget, threads):
    r = v9_r(cell)
    r_sets = [f"R={r}", f"max_ball_k={DEEP.max_ball_k(r)}"]
    out = []
    for arm in arms(cell):
        preset, extra = ("v9", ACCOUNTING + r_sets) if arm == "v9acct" else ("final", r_sets)
        name = run_name(cell, budget, arm)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=0,
                                variant=DEEP.variant(dataset))
        out.append((name, [f"preset={preset}"] + sets + extra))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget, arm)}/{f}" for arm in arms(cell) for f in FILES]
