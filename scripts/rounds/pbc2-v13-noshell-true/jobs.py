"""pbc2-v13-noshell-true: the no-shells ablation arm with the shell sample really off (--no-shells: p = 0, intruder feature constant
at fit and serve time). Each job is the cell's final seed-0 headline job plus no_shells=true; nothing else changes. Seed 0, untimed.
1% on SPACEV, LAION and TriviaQA; 0.1% on MedRAG."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "pbc2-v13-noshell-true"
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
# cell: (round of its final seed-0 headline run, budget)
SOURCE = {
    "spacev-aker-0.6": ("p94c-v6-headline-v13", 0.01),
    "spacev-aker-0.99": ("p99zzsa-v13-headline099", 0.01),
    "rc-diffusiondb": ("pb1-v6-headline", 0.01),
    "triviaqa-ip-0.6": ("p9zle-headline-v13-tq", 0.01),
    "triviaqa-ip-0.99": ("p9zle-headline-v13-tq", 0.01),
    "medrag-ip-100k": ("p9zzm1-headline-v13", 0.001),
}
CELLS = {"spacev": ["spacev-aker-0.6", "spacev-aker-0.99"], "laion": ["rc-diffusiondb"],
         "triviaqa": ["triviaqa-ip-0.6", "triviaqa-ip-0.99"], "medrag": ["medrag-ip-100k"]}


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_") + "_ns", Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cells(dataset):
    return [(cell, SOURCE[cell][1]) for cell in CELLS[dataset]]


def run_name(cell, budget):
    return f"{cell}_b{budget:g}_noshell_s0"


def jobs(dataset, cell, budget, threads):
    rnd, _ = SOURCE[cell]
    out = []
    for name, sets in load(rnd).jobs(dataset, cell, budget, threads):
        if name == f"{cell}_b{budget:g}_s0":
            new = run_name(cell, budget)
            sets = [f"out={common.RUNS / RUN / dataset / new}" if s.startswith("out=") else s for s in sets]
            out.append((new, sets + ["no_shells=true"]))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget)}/{f}" for f in FILES]
