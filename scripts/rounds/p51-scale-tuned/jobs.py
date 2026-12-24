"""p51-scale-tuned: ReCal on the final preset against database size with the search list core_ef1 tuned per prefix and cache share
(p50-scale-tune), seeds 0, 1 and 2, as p17a-scale-ours otherwise (SPACEV Zipf 0.6 and 0.99, cache 1% and 10%, 1M to 100M vectors,
exact backend, own 4-bit shell samples). The 10M cells keep their own tuned search list, so their seed-0 runs are those of p17a
and p17b and only seeds 1 and 2 run here. Needs the preps of p16-scale-prep and the tuning files of p50-scale-tune."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common


def _p17a():
    spec = importlib.util.spec_from_file_location("p17a_jobs", Path(__file__).parent.parent / "p17a-scale-ours" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P17A = _p17a()
RUN = "p51-scale-tuned"
SEEDS = (0, 1, 2)


def seeds_of(cell):
    return SEEDS[1:] if bs.scale_split(cell)[1] == bs.BASE_N else SEEDS


def cells(dataset):
    return P17A.cells(dataset)


def jobs(dataset, cell, budget, threads):
    own = bs.scale_split(cell)[1] != bs.BASE_N
    out = []
    for seed in seeds_of(cell):
        name = f"{cell}_b{budget:g}_s{seed}"
        run_dir = common.RUNS / RUN / dataset / name
        sets = common.base_sets(cell, budget, run_dir, None, threads, seed=seed, labels=False, variant=P17A.VARIANT(dataset),
                                tuning_cell=None if own else bs.scale_parent(cell))
        out.append((name, ["preset=final"] + sets + P17A.OWN_CODES))
    return out


def expected(dataset, cell, budget):
    return [str(common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_s{s}" / "ogreedy.json") for s in seeds_of(cell)]
