"""p03b-aker-k100: the k = 100 runs of p03-aker (tuning, selection, timed Aker and Proximity+), redone on the deep k = 100 labels.

p03-aker tuned k = 100 on the k = 10 DiskANN file, which is only 20 answers deep. Here tuning reads backends/<cell>-k100
(baseline_settings.backend_file). Outputs go to the p03-aker folders, where p06b-replay and p09-vark look for them."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

spec = importlib.util.spec_from_file_location("p03_aker", Path(__file__).parent.parent / "p03-aker" / "jobs.py")
AKER = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AKER)

RUN = AKER.RUN


def cells(dataset):
    return [c for c in AKER.cells(dataset) if c in bs.VARYK_CELLS or (common.DRY and c in bs.DECISION)]


def jobs(dataset, cell, budget, threads):
    return []


def k100_variants(cell, budget):
    return [(T, k) for T, k in AKER.variants(cell, budget) if k == 100]


def post(dataset, cell, budget, threads):
    steps = [("build_aker", bs.aker_build_command(), AKER.BUILD_MARKER, [])]
    for T, k in k100_variants(cell, budget):
        steps += AKER.tune_steps(cell, budget, T, k)
        steps += [AKER.timed_step(dataset, cell, budget, T, k, mode) for mode in ("aker", "prox")]
    return steps


def expected(dataset, cell, budget):
    out = []
    for T, k in k100_variants(cell, budget):
        out.append(str(bs.tuned_path("aker", cell, budget, T, k)))
        out += [str(AKER.out_dir(dataset, cell, budget, T, k, mode) / "aker.json") for mode in ("aker", "prox")]
    return out
