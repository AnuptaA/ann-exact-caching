"""p9zx3-restart-factors-v6: R and the abstention restart separated on the MedRAG cells whose hit rate fell under final-v6 (budget 0.3%,
and T = 0.95 at 0.1%). Arms: Rnew = R 128 / max_ball_k 100 (final-v6 depth), Rold = R 100 / max_ball_k 50 (old depth); on = restart on
(preset final-v6), off = restart off (preset final). Rnew_on and Rold_off already exist for the seeds they ran (p98za, p98zb, p98zc,
p02, p07, p9zx1); this round adds the other arms and the missing seeds, three seeds per arm in all. Same ef1 as the runs compared
with. Untimed."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p9zx3-restart-factors-v6"
CELL = "medrag-ip-100k"
SEEDS = (0, 1, 2)
DEPTH = {"Rnew": (128, 100), "Rold": (100, 50)}
PRESET = {"on": common.PRESET_V6, "off": common.PRESET}
# (budget, target) -> [(arm depth, restart, seeds)]
ARMS = {
    (0.003, 0.9): [("Rnew", "off", SEEDS), ("Rold", "on", SEEDS)],
    (0.001, 0.95): [("Rnew", "off", SEEDS), ("Rold", "on", SEEDS), ("Rnew", "on", SEEDS[1:]), ("Rold", "off", SEEDS[1:])],
}
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")


def _variant():
    spec = importlib.util.spec_from_file_location("f02_headline", Path(__file__).parent.parent / "p02-headline" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DEEP.variant("medrag")


def cells(dataset):
    return [(CELL, budget) for budget, _ in ARMS]


def _target(budget):
    return next(t for b, t in ARMS if b == budget)


def run_name(cell, budget, depth, restart, seed):
    return f"{cell}_b{budget:g}_T{_target(budget):g}_{depth}_{restart}_s{seed}"


def _arms(budget):
    return [(d, r, s) for d, r, seeds in ARMS[(budget, _target(budget))] for s in seeds]


def jobs(dataset, cell, budget, threads):
    out = []
    for depth, restart, seed in _arms(budget):
        name = run_name(cell, budget, depth, restart, seed)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                variant=_variant(), deep=DEPTH[depth])
        out.append((name, [f"preset={PRESET[restart]}"] + sets + [f"target={_target(budget):g}"]))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, budget, d, r, s)}/{f}" for d, r, s in _arms(budget) for f in FILES]
