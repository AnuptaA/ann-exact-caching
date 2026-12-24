"""p70-rcost: what a deeper miss list costs DiskANN.

Per cell, at the cell's base node cache and tuned search list L: single-client latency (mean, p50, p99) and mean disk reads per
query (4 KB) of a normal query (k = 10 at L) and of deep queries (k = R at max(L, R)) for each R, on the same requests as the
p01e-latency DiskANN-alone point. TriviaQA: R in 100 (the current deep list), 128, 250, 500; LAION: 100, 128, 250.
Timed: run it with nothing else on the machine; the cells run one after the other. Inputs: p01e-latency nodes_check."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p70-rcost"
STOP_ON_FAILURE = True
DRIVER = "scripts/rounds/p70-rcost/driver.py"
CELLS = {"triviaqa": ["triviaqa-ip-0.6", "triviaqa-ip-0.99"], "laion": ["rc-diffusiondb"]}
R_LIST = {"triviaqa": (100, 128, 250, 500), "laion": (100, 128, 250)}


def _f01():
    spec = importlib.util.spec_from_file_location("f01_latency", Path(__file__).parent.parent / "p01e-latency" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F01 = _f01()


def cells(dataset):
    return [(cell, F01.decision(dataset, cell)) for cell in CELLS.get(dataset, [])]


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    name = f"{cell}_rcost"
    out = common.RUNS / RUN / dataset / name
    cmd = (f"{common.PY} {DRIVER} --cell {cell} --out {out} --check {F01.check_path(dataset, cell)} --r-list "
           + " ".join(str(r) for r in R_LIST[dataset]))
    return [(name, cmd, str(out / "rcost.json"), [])]


def expected(dataset, cell, budget):
    return [f"{cell}_rcost/{f}" for f in ("rcost.json", "perquery.npz", "DONE")]
