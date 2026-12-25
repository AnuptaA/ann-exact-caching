"""p77b-label-check: label check of the SPACEV scaling preps. For every prefix (1M to 100M) and Zipf, the exact top-10 of 100 random
queries by brute force over the first N base vectors is compared with the top-500 label file of that prep (the file ReCal, Aker and
Proximity+ read at that size); 2,000 random base rows are also compared with the raw SPACEV1B pieces. Untimed, read-only on the preps.
Result: label_check/<cell>.json per cell. Needs the preps of p16-scale-prep and p17-scale-prep10m. Instance: the spacev instance."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "p77b-label-check"
SIM = f"{common.PY} simulations/approximate_hits"
BUDGET = 0.01


def cells(dataset):
    if dataset != "spacev":
        return []
    out = [(c, b) for c, b in bs.scale_cells() if b == BUDGET]
    return out[:1] if common.DRY else out


def jobs(dataset, cell, budget, threads):
    return []


def result_file(cell):
    return f"{common.RES}/label_check{common.dry_tag()}/{cell}.json"


def post(dataset, cell, budget, threads):
    out = result_file(cell)
    cmd = f"{SIM}/label_check.py {cell} {out}"
    return [(f"{cell}_labelcheck", cmd, out, [out])]
