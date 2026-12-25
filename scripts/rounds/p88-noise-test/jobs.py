"""p88-noise-test: run-to-run spread of ReCal on SPACEV with identical settings (flag off), untimed. 30M Zipf 0.99 cache 1% seed 0
twice with core_threads=1 (are one-thread runs deterministic?), and the three lockout runs again with the same args as p51-scale-tuned
(100M Zipf 0.6 seeds 0 and 1, 30M Zipf 0.6 seed 2; default threads, abstain_restart=False). Needs the preps of p16-scale-prep and
the tuning files of p50-scale-tune. Instance: spacev."""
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
RUN = "p88-noise-test"
BUDGET = 0.01
# cell: list of (arm, seed, threads or None for the round's default)
ARMS = {
    "spacev-aker-0.99-n30000000": [("thr1_a", 0, 1), ("thr1_b", 0, 1)],
    "spacev-aker-0.6-n100000000": [("off", 0, None), ("off", 1, None)],
    "spacev-aker-0.6-n30000000": [("off", 2, None)],
}
DRY_CELLS = [("spacev-aker-0.6-n1000000", BUDGET)]
DRY_ARMS = [("thr1_a", 0, 1), ("off", 0, None)]


def arms_of(cell):
    return DRY_ARMS if common.DRY else ARMS[cell]


def cells(dataset):
    if dataset != "spacev":
        return []
    return DRY_CELLS if common.DRY else [(cell, BUDGET) for cell in ARMS]


def name_of(cell, budget, arm, seed):
    return f"{cell}_b{budget:g}_{arm}_s{seed}"


def jobs(dataset, cell, budget, threads):
    out = []
    for arm, seed, thr in arms_of(cell):
        name = name_of(cell, budget, arm, seed)
        run_dir = common.RUNS / RUN / dataset / name
        sets = common.base_sets(cell, budget, run_dir, None, thr or threads, seed=seed, labels=False, variant=P17A.VARIANT(dataset))
        out.append((name, ["preset=final"] + sets + P17A.OWN_CODES + ["abstain_restart=False"]))
    return out


def expected(dataset, cell, budget):
    return [str(common.RUNS / RUN / dataset / name_of(cell, budget, arm, seed) / "ogreedy.json") for arm, seed, _ in arms_of(cell)]
