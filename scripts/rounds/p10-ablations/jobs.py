"""p10-ablations (Phase 4), all on the final preset, DiskANN labels, full streams, seed 0 (seed 1 too when RECAL_ABL_SEED1=1):
  ablations   six decision cells: mini cache on, damage budget off, no free-memory admission, no shell sample, entries of 20,
              no recalibration (the reference design's ablate_v8 switches, analyze_ablations.py)
  constants   five constants at 1/2x and 2x on SPACEV 0.6, LAION and MedRAG (30 runs): batch, calibration window, centers probed,
              score balls, free-memory ball size
  shell codes the cache's own n-bit shell codes (4, 8, 16 bits, f 0.85) against the PQ arm of p02-headline (the reference design's Table 8)
The overhead table needs no runs: it reads the stage split and exchange times of the timed runs (r11/r12-style steps in Phase 1)
and the update runs (Phase 5)."""
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p10-ablations"
SEEDS = (0, 1) if os.environ.get("RECAL_ABL_SEED1") == "1" else (0,)
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
ABLATIONS = {
    "mini": ["mini_cache_share=0.02"],
    "nodebt": ["debt_budget=0", "debt_auto=False"],
    "noadmit": ["og_admit_all=0"],
    "noshell": ["f=1.0"],
    "k20": ["max_ball_k=20"],
    "nocal": ["freeze_lambda_at=-1"],
}
CONSTANT_CELLS = ("spacev-aker-0.6", "rc-diffusiondb", "medrag-ip-100k")
# name -> (option, value at 1/2x, value at 2x); the preset values are 1000, 20000, 64, 3 and 20. Score balls: 1.5 is not
# a count, so the lower arm is 2.
CONSTANTS = {
    "batch": ("batch", 500, 2000),
    "window": ("cal_span", 10000, 40000),
    "centers": ("core_ball_m", 32, 128),
    "scoreballs": ("n_balls", 2, 6),
    "freeball": ("og_admit_all", 10, 40),
}
SHELL_CODES = {f"sq{b}": ["core_shell_code=sq", f"bits={b}", "f=0.85"] for b in (4, 8, 16)}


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
    if cell in CONSTANT_CELLS:
        for name, (opt, half, double) in CONSTANTS.items():
            out[f"{name}_half"] = [f"{opt}={half}"]
            out[f"{name}_double"] = [f"{opt}={double}"]
    return out


def run_name(cell, arm, seed):
    return f"{cell}_{arm}_s{seed}"


def jobs(dataset, cell, budget, threads):
    out = []
    for arm, extra in arms(cell).items():
        for seed in SEEDS:
            name = run_name(cell, arm, seed)
            sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                    variant=DEEP.variant(dataset))
            out.append((name, ["preset=final"] + sets + extra))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, a, s)}/{f}" for a in arms(cell) for s in SEEDS for f in FILES]
