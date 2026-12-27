"""Shared by the scale-cache-* rounds: the scaling cells of the chosen sizes with DiskANN labels (RECAL_SCALE_DISKANN=1)."""
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import baseline_settings as bs
import common

SEEDS = (0, 1, 2)


def load(rnd):
    path = Path(__file__).parent / rnd / "jobs.py"
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sizes():
    return tuple(int(x) for x in os.environ.get("RECAL_SCALE_SIZES", "1000000").split())


def cells(dataset):
    if dataset != "spacev":
        return []
    return [(c, b) for c, b in bs.scale_cells() if bs.scale_split(c)[1] in sizes()]
