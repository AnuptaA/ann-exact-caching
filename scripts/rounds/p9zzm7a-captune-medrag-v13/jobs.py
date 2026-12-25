"""p9zzm7a-captune-medrag-v13: R and max_ball_k at MedRAG 0.3% on the v13 core, final-v6 preset (restart on). Rule R = 128, max_ball_k = 100
against R = 100, max_ball_k = 50. Full stream, 3 seeds: the rule arm is p9zzm1-headline-v13, so only R = 100 / 50 runs here. Prefix
runs (max_queries = 40,000, as the p84 family), both arms, 3 seeds. Same ef1 as the headline. Untimed."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p9zzm7a-captune-medrag-v13"
CELL = "medrag-ip-100k"
BUDGET = 0.003
SEEDS = (0, 1, 2)
PREFIX = 40000
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
RULE, OLD = (128, 100), (100, 50)
# (depth, max_queries or None, seeds)
ARMS = [(OLD, None, SEEDS), (RULE, PREFIX, SEEDS), (OLD, PREFIX, SEEDS)]


def _variant():
    spec = importlib.util.spec_from_file_location("f02_headline", Path(__file__).parent.parent / "p02-headline" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DEEP.variant("medrag")


def cells(dataset):
    return [(CELL, BUDGET)]


def run_name(cell, depth, max_queries, seed):
    kind = f"p{max_queries // 1000}k" if max_queries else "full"
    return f"{cell}_b{BUDGET:g}_R{depth[0]}_cap{depth[1]}_{kind}_s{seed}"


def _runs():
    return [(d, q, s) for d, q, seeds in ARMS for s in seeds]


def jobs(dataset, cell, budget, threads):
    out = []
    for depth, max_queries, seed in _runs():
        name = run_name(cell, depth, max_queries, seed)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, max_queries, threads, seed=seed,
                                variant=_variant(), deep=depth)
        out.append((name, [f"preset={common.PRESET_V6}"] + sets))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, d, q, s)}/{f}" for d, q, s in _runs() for f in FILES]
