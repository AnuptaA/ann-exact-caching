"""v02-graphbytes: r09's SPACEV cells (0.6 and 0.99, seed 0, R = 100, PQ shells, DiskANN labels, final preset) rerun after
ReCal's charged graph bytes gained the label map and element levels (36 bytes per graph element). Compare with r09."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "v02-graphbytes"
DATASETS = ("spacev",)


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R09 = _module("r09-diskannpq")


def cells(dataset):
    return R09.cells(dataset) if dataset in DATASETS else []


def jobs(dataset, cell, budget, threads):
    out = []
    for name, sets in R09.jobs(dataset, cell, budget, threads):
        if not name.endswith("_s0"):
            continue
        out.append((name, [s.replace("r09-diskannpq", RUN) for s in sets]))
    return out
