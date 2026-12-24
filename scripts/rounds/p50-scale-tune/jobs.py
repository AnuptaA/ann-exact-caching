"""p50-scale-tune: the tuned search list core_ef1 of every SPACEV scaling prefix and cache share, e01-style.

p17a-scale-ours gave every prefix the search list tuned for the 10M cell, but a cache of the same share holds more vectors at
larger sizes. This round builds the cold-start state of each prefix cell (exact backend, own 4-bit shell samples, as p17a) and
runs tune_core.py on it. The 10M cells keep their own tuning. Needs the preps of p16-scale-prep. Instance: the spacev instance."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common


def _load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E01 = _load("e01-tune-budgets")
RUN = "p50-scale-tune"
OWN_CODES = ["core_shell_code=sq", "f=0.85"]


def cells(dataset):
    if dataset != "spacev":
        return []
    return [(c, b) for c, b in bs.scale_cells() if bs.scale_split(c)[1] != bs.BASE_N]


def jobs(dataset, cell, budget, threads):
    name, m, pool = E01.final_variant(dataset)
    job = f"state_{cell}_b{budget:g}_{name}"
    run_dir = common.RUNS / RUN / dataset / job
    sets = common.base_sets(cell, budget, run_dir, E01.TUNE.COLD_START_QUERIES, threads, labels=False, design_ef1=True)
    sets += E01.TUNE.accounting_sets(m, pool) + OWN_CODES + [f"save_state={common.state_file(cell, budget, name)}"]
    return [(job, sets)]


def post(dataset, cell, budget, threads):
    name, m, _ = E01.final_variant(dataset)
    tuning = common.tuning_file(cell, budget, name)
    cmd = (f"{common.PY} simulations/approximate_hits/tune_core.py --workload {cell} --budget {budget:g} --threads {threads} "
           f"--graph-m {m} --state {common.state_file(cell, budget, name)} --out {tuning}")
    return [(f"tune_{cell}_b{budget:g}_{name}", cmd, tuning, [tuning])]
