"""p81-abstain-restart: ReCal with --abstain-restart (off in the final preset) on the SPACEV scaling cells where the cutoff was lost
for 20 or more batches in a row (lockout_streaks): 100M Zipf 0.6 cache 1% seeds 0 and 1, 30M Zipf 0.6 cache 1% seed 2, plus the
30M Zipf 0.99 cache 1% cell (seed 0, expected unchanged). The same search lists as p51-scale-tuned and p67-cutoff-diag; the existing
runs are the comparison. Untimed. Needs the preps of p16-scale-prep and the tuning files of p50-scale-tune. Instance: spacev."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common


def _p17a():
    spec = importlib.util.spec_from_file_location("p17a_jobs", Path(__file__).parent.parent / "p17a-scale-ours" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P17A = _p17a()
RUN = "p81-abstain-restart"
SEEDS = {"spacev-aker-0.6-n100000000": (0, 1), "spacev-aker-0.6-n30000000": (2,), "spacev-aker-0.99-n30000000": (0,)}
BUDGET = 0.01
DRY_CELLS = [("spacev-aker-0.6-n1000000", BUDGET)]
DRY_SEEDS = (0,)


def seeds_of(cell):
    return DRY_SEEDS if common.DRY else SEEDS[cell]


def cells(dataset):
    if dataset != "spacev":
        return []
    return DRY_CELLS if common.DRY else [(cell, BUDGET) for cell in SEEDS]


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in seeds_of(cell):
        name = f"{cell}_b{budget:g}_restart_s{seed}"
        run_dir = common.RUNS / RUN / dataset / name
        sets = common.base_sets(cell, budget, run_dir, None, threads, seed=seed, labels=False, variant=P17A.VARIANT(dataset))
        out.append((name, ["preset=final"] + sets + P17A.OWN_CODES + ["abstain_restart=True"]))
    return out


def expected(dataset, cell, budget):
    return [str(common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_restart_s{s}" / "ogreedy.json") for s in seeds_of(cell)]
