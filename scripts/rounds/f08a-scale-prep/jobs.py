"""f08a-scale-prep: the SPACEV prefix preps of the scaling study (Phase 8): the exact top-500 over the first N vectors of the base,
same queries and streams as the 10M prep. 1M and 3M: scale_prep.py; 30M and 100M: scale_big_prep.py (the 100M float32 base from the
SPACEV1B pieces, a check against the 10M base, then the prep). The 10M point is the headline run of Phase 2. Instance: recal-scale."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "f08a-scale-prep"
SIM = f"{common.PY} simulations/approximate_hits"
BIG = 3_000_000       # prefixes above this one come from scale_big_prep.py
BASE = "datasets/aker/spacev1b/spacev-100m-f32.npy"
SINGLE = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"


def cells(dataset):
    return bs.scale_cells() if dataset == "scale" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    z, n = bs.scale_split(cell)
    src = f"spacev-aker-{z}"
    marker = f"{common.RES}/online/{cell}/PREP_DONE"
    if n <= BIG:
        return [(f"{cell}_prep", f"OMP_NUM_THREADS={threads} {SIM}/scale_prep.py {src} {n}", marker, [])]
    check = f"{common.RES}/online/{src}/SCALE_CHECK_OK"
    return [
        ("base_100m", f"{SINGLE} {SIM}/scale_big_prep.py base", BASE, []),
        (f"{src}_check", f"{SINGLE} {SIM}/scale_big_prep.py check {src} && touch {check}", check, []),
        (f"{cell}_prep", f"{SINGLE} PREP_WORKERS={threads * 2} {SIM}/scale_big_prep.py prep {src} {n}", marker, []),
    ]


def expected(dataset, cell, budget):
    return [f"{common.RES}/online/{cell}/{f}" for f in ("top500.npy", "meta.json", "PREP_DONE")]
