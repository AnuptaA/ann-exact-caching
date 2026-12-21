"""r09-diskannpq: DiskANN's in-memory PQ codes as shell samples (a 4-byte id per sample, f 0.99, the reference design's PQ setting) on the final
preset at R = 100, K'max 50, DiskANN labels, full streams, seeds 0 and 1, six cells. The own-code arm at R = 100 is r07/r07b."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r09-diskannpq"
R = 100
MAX_BALL_K = 50
SEEDS = (0, 1)
PQ_DIR = {"spacev": "backends/spacev10m/diskann", "triviaqa": "backends/index_study/aker_tqa/index",
          "rc-diffusiondb": "backends/rc-diffusiondb/diskann", "medrag-ip-100k": "backends/medrag-ip/diskann"}


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _module("r04-deeplist")


def cells(dataset):
    return DEEP.cells(dataset)


def pq_dir(cell):
    return f"{common.RES}/{PQ_DIR[common.family(cell)]}"


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in SEEDS:
        name = f"{cell}_R{R}_pq_s{seed}"
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                variant=DEEP.variant(dataset))
        sets += [f"R={R}", f"max_ball_k={MAX_BALL_K}", "core_shell_code=pq", "f=0.99", f"core_pq_dir={pq_dir(cell)}"]
        out.append((name, ["preset=final"] + sets))
    return out
