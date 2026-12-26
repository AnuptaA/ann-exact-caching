"""pbc3-v13-spacev-multishift: SPACEV Zipf 0.6 at 1% on the multishift stream (start mix, mild shift, full shift, return), final-v6
on v13, seed 0, untimed. The job is the cell's final seed-0 headline job (p94c-v6-headline-v13) with only the stream changed."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "pbc3-v13-spacev-multishift"
CELL = "spacev-aker-0.6"
BUDGET = 0.01
SOURCE = "p94c-v6-headline-v13"
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_") + "_ms", Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cells(dataset):
    return [(CELL, BUDGET)] if dataset == "spacev" else []


def run_name(cell, budget):
    return f"{cell}_b{budget:g}_multishift_s0"


def jobs(dataset, cell, budget, threads):
    out = []
    for name, sets in load(SOURCE).jobs(dataset, cell, budget, threads):
        if name == f"{cell}_b{budget:g}_s0":
            new = run_name(cell, budget)
            sets = [s for s in sets if not s.startswith("stream=")]
            sets = [f"out={common.RUNS / RUN / dataset / new}" if s.startswith("out=") else s for s in sets]
            out.append((new, sets + ["stream=multishift"]))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget)}/{f}" for f in FILES]
