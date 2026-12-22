"""p17-scale-prep10m: the 10M point of the scaling study as a prefix prep (hard links to the headline prep's queries, streams and exact
top-500, whole base), so p17a-scale-ours and p18b-scale-aker run it on exact labels like the other sizes. No computation worth timing.
The published p16-scale-prep predates this point, hence its own round (it sorts before p17a)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "p17-scale-prep10m"


def cells(dataset):
    return [c for c in bs.scale_cells() if bs.scale_split(c[0])[1] == bs.BASE_N] if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    z, n = bs.scale_split(cell)
    marker = f"{common.RES}/online/{cell}/PREP_DONE"
    return [(f"{cell}_prep", f"OMP_NUM_THREADS={threads} {common.PY} simulations/approximate_hits/scale_prep.py spacev-aker-{z} {n}", marker, [])]


def expected(dataset, cell, budget):
    return [f"{common.RES}/online/{cell}/{f}" for f in ("top500.npy", "meta.json", "PREP_DONE")]
