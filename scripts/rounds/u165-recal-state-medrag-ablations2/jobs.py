"""u165-recal-state-medrag-ablations2: second pass of the MedRAG 0.1% bestball arm of u164 (its state, 5,253,812 B, was over the
4.14 MB bound and the run ended at 1.0095 M). Only the budget changes: M minus that state plus a 10% margin. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import state_rerun as sr

RUN = "u165-recal-state-medrag-ablations2"
SOURCE = "p9zzm4-ablations-v13"
STOP_ON_FAILURE = False
HERE = f"scripts/rounds/{RUN}"
SEEDS = (0,)
CELL = "medrag-ip-100k"
BOUND = (5_253_812, 0.10)
ARMS = ("bestball",)
STATE = {f"{CELL}_{arm}": BOUND for arm in ARMS}
_SRC = sr.load_source(SOURCE)


def cells(dataset):
    return [(c, b) for c, b in _SRC.cells(dataset) if c == CELL] if dataset == "medrag" else []


def jobs(dataset, cell, budget, threads):
    out = []
    for name, sets in _SRC.jobs(dataset, cell, budget, threads):
        if sr.group_of(name) not in STATE:
            continue
        for new_name, new_sets in sr.with_seeds(name, sets, SEEDS):
            state, growth = STATE[sr.group_of(name)]
            reduced = sr.reduced_budget(float(sr.get_set(sets, "budget")), state, growth, dataset)
            out.append((new_name, sr.rewrite(new_sets, reduced, RUN, dataset, new_name)))
    return out


def meta(dataset, cell, budget):
    return [(n, budget, STATE[sr.group_of(n)][0] * (1 + STATE[sr.group_of(n)][1])) for n, _ in jobs(dataset, cell, budget, 1)]


def report_step(dataset, cell, budget):
    out = common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_report" / "report.json"
    cmd = f"{common.PY} scripts/rounds/state_rerun_report.py {RUN} --dataset {dataset} --cell {cell} --budget {budget:g} --out {out}"
    return (f"{cell}_b{budget:g}_report", cmd, str(out), [])


def post(dataset, cell, budget, threads):
    return [report_step(dataset, cell, budget)]


def expected(dataset, cell, budget):
    return [f"{n}/ogreedy.json" for n, _ in jobs(dataset, cell, budget, 1)] + [f"{cell}_b{budget:g}_report/report.json"]
