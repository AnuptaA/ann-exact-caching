"""p10-ablations (Phase 4), all on the final preset, DiskANN labels, full streams, one seed (0):
  ablations   six decision cells, the bars of the paper's ablation figure: no shells (noshell), balls of size K only (ballk), answers
              from the best ball only (bestball), no recalibration (nocal), no calibration (nocalib), no damage budget B (nodebt), exact backend (exact), the oracle that serves the best-recall set
              of each batch with mean recall >= T (oracle)
  shell codes the cache's own 4-bit shell codes (f 0.85) against the PQ arm of p02-headline (the reference design's Table 8)
The constants sensitivity is p20-sensitivity. The overhead table needs no runs: it reads the stage split and exchange times of the timed runs (r11/r12-style steps in Phase 1)
and the update runs (Phase 5)."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p10-ablations"
SEEDS = (0,)
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
ABLATIONS = {
    "nodebt": ["debt_budget=0", "debt_auto=False"],
    "noshell": ["f=1.0"],
    "ballk": ["max_ball_k=10"],
    "bestball": ["core_serve_balls=1"],
    "nocal": ["freeze_lambda_at=-1"],      # no recalibration after the warm-up
    "nocalib": ["uncalibrated=True"],     # serve when the predicted recall >= T
    "oracle": ["oracle_serve=True"],        # per batch: best true recall first, largest set with mean recall >= T
    "exact": [],
}
EXACT_BACKEND = ("exact",)
SHELL_CODES = {"sq4": ["core_shell_code=sq", "bits=4", "f=0.85"]}


def _head():
    spec = importlib.util.spec_from_file_location("f02_headline", Path(__file__).parent.parent / "p02-headline" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _head().DEEP


def cells(dataset):
    return DEEP.cells(dataset)


def arms(cell):
    out = dict(ABLATIONS)
    out.update(SHELL_CODES)
    return out


def run_name(cell, arm, seed):
    return f"{cell}_{arm}_s{seed}"


def jobs(dataset, cell, budget, threads):
    out = []
    for arm, extra in arms(cell).items():
        for seed in SEEDS:
            name = run_name(cell, arm, seed)
            sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                    labels=arm not in EXACT_BACKEND, variant=DEEP.variant(dataset))
            out.append((name, ["preset=final"] + sets + extra))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, a, s)}/{f}" for a in arms(cell) for s in SEEDS for f in FILES]
