"""pbc5-v13-laion3pct-r100c50: LAION at the 3% budget with R = 100 and max_ball_k = 50 (the cap is the largest menu size below R),
three seeds, untimed. Each job is the pb1-v6-headline job of the cell and seed (R = 250, max_ball_k = 200) with only R, max_ball_k and
the output folder changed."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "pbc5-v13-laion3pct-r100c50"
SOURCE = "pb1-v6-headline"
CELL, BUDGET = "rc-diffusiondb", 0.03
R, CAP = 100, 50
SWAP = {"R=250": f"R={R}", "max_ball_k=200": f"max_ball_k={CAP}"}
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cells(dataset):
    return [(CELL, BUDGET)] if dataset == "laion" else []


def run_name(seed):
    return f"{CELL}_b{BUDGET:g}_r{R}c{CAP}_s{seed}"


def jobs(dataset, cell, budget, threads):
    out = []
    for name, sets in load(SOURCE).jobs(dataset, cell, budget, threads):
        seed = int(name.rsplit("_s", 1)[1])
        new = run_name(seed)
        out.append((new, [f"out={common.RUNS / RUN / dataset / new}" if s.startswith("out=") else SWAP.get(s, s) for s in sets]))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(seed)}/{f}" for seed in range(3) for f in FILES]
