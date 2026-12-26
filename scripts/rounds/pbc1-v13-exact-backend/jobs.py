"""pbc1-v13-exact-backend: the exact-backend ablation arm at each cell's final R and max_ball_k, so the arm differs from the final
run only in the backend. Seed 0, untimed. Each job is the cell's final seed-0 headline job with backend_file and backend_target
removed (the exact top lists of the prep are used instead). LAION and TriviaQA: 1%, R = 250, max_ball_k = 200; MedRAG: 0.1%,
R = 128, max_ball_k = 100. SPACEV already matches its final R and max_ball_k (exact arms of p95c and p99zzsd)."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "pbc1-v13-exact-backend"
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
DROP = ("backend_file=", "backend_target=")
# cell: (round of its final seed-0 headline run, budget)
SOURCE = {
    "rc-diffusiondb": ("pb1-v6-headline", 0.01),
    "triviaqa-ip-0.6": ("p9zle-headline-v13-tq", 0.01),
    "triviaqa-ip-0.99": ("p9zle-headline-v13-tq", 0.01),
    "medrag-ip-100k": ("p9zzm1-headline-v13", 0.001),
}
CELLS = {"laion": ["rc-diffusiondb"], "triviaqa": ["triviaqa-ip-0.6", "triviaqa-ip-0.99"], "medrag": ["medrag-ip-100k"], "spacev": []}


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cells(dataset):
    return [(cell, SOURCE[cell][1]) for cell in CELLS[dataset]]


def run_name(cell, budget):
    return f"{cell}_b{budget:g}_exact_s0"


def jobs(dataset, cell, budget, threads):
    rnd, _ = SOURCE[cell]
    out = []
    for name, sets in load(rnd).jobs(dataset, cell, budget, threads):
        if name == f"{cell}_b{budget:g}_s0":
            new = run_name(cell, budget)
            sets = [f"out={common.RUNS / RUN / dataset / new}" if s.startswith("out=") else s for s in sets
                    if not s.startswith(DROP)]
            out.append((new, sets))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget)}/{f}" for f in FILES]
