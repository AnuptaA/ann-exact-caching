"""p59d-cutoff-diag: why the cutoff lambda is undefined. ReCal seed 0 on the final preset with the tuned search list of
p50-scale-tune at SPACEV 100M, Zipf 0.6, cache 1% (where the policy stops serving mid-stream in p17a and p51) and at 30M, Zipf 0.99,
cache 1% (the dip), each with the damage budget on (final preset) and off (the nodebt ablation: debt_budget=0, debt_auto=False).
Every batch entry of ogreedy.json carries cutoff_diag, which names the failing condition when lambda is undefined. Untimed.
Needs the preps of p16-scale-prep and the tuning files of p50-scale-tune. Instance: the spacev instance."""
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
RUN = "p59d-cutoff-diag"
CELLS = [("spacev-aker-0.6-n100000000", 0.01), ("spacev-aker-0.99-n30000000", 0.01)]
DRY_CELLS = [("spacev-aker-0.6-n1000000", 0.01)]
ARMS = {"debt": [], "nodebt": ["debt_budget=0", "debt_auto=False"]}


def cells(dataset):
    if dataset != "spacev":
        return []
    return DRY_CELLS if common.DRY else CELLS


def jobs(dataset, cell, budget, threads):
    out = []
    for arm, extra in ARMS.items():
        name = f"{cell}_b{budget:g}_{arm}_s0"
        run_dir = common.RUNS / RUN / dataset / name
        sets = common.base_sets(cell, budget, run_dir, None, threads, seed=0, labels=False, variant=P17A.VARIANT(dataset))
        out.append((name, ["preset=final"] + sets + P17A.OWN_CODES + extra))
    return out


def expected(dataset, cell, budget):
    return [str(common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_{arm}_s0" / "ogreedy.json") for arm in ARMS]
