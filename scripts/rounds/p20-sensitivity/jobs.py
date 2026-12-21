"""p20-sensitivity: five constants at 1/2x and 2x (batch, calibration window, centers probed, score balls, free-memory ball size),
final preset, DiskANN labels, full streams, one seed (0). Ten runs per cell. Undecided at the time of writing, so it sorts last.

RECAL_SENS_SCOPE selects the cells: all (default: the six decision cells, 1%; MedRAG 0.1%) or two (SPACEV 0.6 and LAION at 1%)."""
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p20-sensitivity"
SEEDS = (0,)
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
TWO_CELLS = ("spacev-aker-0.6", "rc-diffusiondb")
# name -> (option, value at 1/2x, value at 2x); the preset values are 1000, 20000, 64, 3 and 20. Score balls: 1.5 is not
# a count, so the lower arm is 2.
CONSTANTS = {
    "batch": ("batch", 500, 2000),
    "window": ("cal_span", 10000, 40000),
    "centers": ("core_ball_m", 32, 128),
    "scoreballs": ("n_balls", 2, 6),
    "freeball": ("og_admit_all", 10, 40),
}


def _head():
    spec = importlib.util.spec_from_file_location("p02_headline", Path(__file__).parent.parent / "p02-headline" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _head().DEEP


def scope():
    value = os.environ.get("RECAL_SENS_SCOPE", "all")
    if value not in ("all", "two"):
        raise SystemExit(f"RECAL_SENS_SCOPE must be all or two, not {value!r}")
    return value


def cells(dataset):
    found = DEEP.cells(dataset)
    return found if scope() == "all" else [c for c in found if c[0] in TWO_CELLS]


def arms():
    out = {}
    for name, (opt, half, double) in CONSTANTS.items():
        out[f"{name}_half"] = [f"{opt}={half}"]
        out[f"{name}_double"] = [f"{opt}={double}"]
    return out


def run_name(cell, arm, seed):
    return f"{cell}_{arm}_s{seed}"


def jobs(dataset, cell, budget, threads):
    out = []
    for arm, extra in arms().items():
        for seed in SEEDS:
            name = run_name(cell, arm, seed)
            sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                    variant=DEEP.variant(dataset))
            out.append((name, ["preset=final"] + sets + extra))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, a, s)}/{f}" for a in arms() for s in SEEDS for f in FILES]
