"""u164-recal-state-medrag-ablations: the nine MedRAG 0.1% ablation arms of p9zzm4-ablations-v13 (bestball, nocalib, nocal, nodebt,
noshell, oracle, sq4, exact, ballk), seed 0, with the state upper bound taken out of the budget.

Only the budget changes: M minus the 1,346-vector bound of the headline cell (4,140,296 B) plus a 10% margin. The own-codes arm
(sq4, f = 0.85) is one of the nine; the backend's PQ-codes arm is the headline run of u098. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import state_rerun as sr

RUN = "u164-recal-state-medrag-ablations"
SOURCE = "p9zzm4-ablations-v13"
STOP_ON_FAILURE = False
HERE = f"scripts/rounds/{RUN}"
SEEDS = (0,)
CELL = "medrag-ip-100k"
BOUND = (1_346 * 3076, 0.10)
ARMS = ("bestball", "nocalib", "nocal", "nodebt", "noshell", "oracle", "sq4", "exact", "ballk")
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
