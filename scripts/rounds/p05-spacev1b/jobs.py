"""p05-spacev1b: SPACEV1B pieces vectors_1.bin to vectors_3.bin (the first 100M vectors) fetched from the public SPTAG release,
checked against the 10M base, and the 100M float32 base written. Runs on the spacev instance between p04 and p06, alone, so the
download does not overlap timed steps. After it p16-scale-prep skips its fetch and base steps (their markers exist)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p05-spacev1b"
SIM = f"{common.PY} simulations/approximate_hits"
HERE = "scripts/rounds/p05-spacev1b"
PIECES = "datasets/aker/spacev1b/base"
BASE = "datasets/aker/spacev1b/spacev-100m-f32.npy"
CHECK = "datasets/aker/spacev1b/PREFIX10M_OK"
SINGLE = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"


def cells(dataset):
    return [("spacev1b", 0.0)] if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    return [
        ("fetch_pieces", f"bash {HERE}/fetch_pieces.sh {PIECES}", f"{PIECES}/vectors_3.bin", []),
        ("check_prefix_10m", f"{SINGLE} {common.PY} {HERE}/check_prefix.py {PIECES}", CHECK, []),
        ("base_100m", f"{SINGLE} {SIM}/scale_big_prep.py base", BASE, []),
    ]


def expected(dataset, cell, budget):
    return []
