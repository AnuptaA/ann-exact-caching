"""u153b-recal-state-spacev-lance06: SPACEV LanceDB Zipf 0.6 (1%, seeds 0-2, untimed) with LanceDB's own answers as labels and the
complete state taken out of the budget.

u135's Zipf 0.6 jobs (which carried the DiskANN r128 labels; their outputs are not valid) with the labels file replaced by
spacev-aker-0.6-lance/lance.npz and the budget from the state of the LanceDB-labelled run t13c-lance-spacev-rerun (seed 0): 1% minus
the largest complete state plus a 5% margin."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import state_rerun as sr

RUN = "u153b-recal-state-spacev-lance06"
SOURCE = "u135-recal-state-spacev-lance3"
STOP_ON_FAILURE = False
GROUP = "spacev-aker-0.6_R100_lancepq"
STATE_BYTES = 2_256_668
GROWTH = 0.05
SEEDS = (0, 1, 2)
STATE = {GROUP: STATE_BYTES}
LANCE_LABELS = "{res}/backends/{cell}-lance/lance.npz"
SRC = sr.load_source(SOURCE)
CELL = "spacev-aker-0.6"
BUDGET = 0.01


def cells(dataset):
    return [(CELL, BUDGET)] if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    value = sr.reduced_budget(budget, STATE_BYTES, GROWTH, dataset, GROUP)
    out = []
    for name, sets in SRC.jobs(dataset, cell, budget, threads):
        if sr.group_of(name) != GROUP:
            continue
        sets = [f"backend_file={LANCE_LABELS.format(res=common.RES, cell=cell)}" if s.startswith("backend_file=") else s
                for s in sets]
        out.append((name, sr.rewrite(sets, value, RUN, dataset, name)))
    return out


def meta(dataset, cell, budget):
    return [(n, budget, STATE_BYTES * (1 + GROWTH)) for n, _ in jobs(dataset, cell, budget, 1)]


def post(dataset, cell, budget, threads):
    out = common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_report" / "report.json"
    cmd = (f"{common.PY} scripts/rounds/state_rerun_report.py {RUN} --dataset {dataset} --cell {cell} "
           f"--budget {budget:g} --out {out}")
    return [(f"{cell}_b{budget:g}_report", cmd, str(out), [])]


def expected(dataset, cell, budget):
    return [f"{n}/ogreedy.json" for n, _ in jobs(dataset, cell, budget, 1)] + [f"{cell}_b{budget:g}_report/report.json"]
