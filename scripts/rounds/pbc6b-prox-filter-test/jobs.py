"""pbc6b-prox-filter-test: does the vendored shim leave the series filter env to the old aker_prox library?

One cell (TriviaQA 0.6, 1%), Proximity+ at its tuned setting, a 30000-request prefix, untimed, three times: with the tuned
AKER_FILTER_EF_SEARCH/EF_CONSTRUCTION, with both unset (library default), and with 8/4. Different hit counts between the
runs mean the env reaches the library through this shim."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "pbc6b-prox-filter-test"
DATASETS = ("triviaqa",)
HERE = f"scripts/rounds/{RUN}"
CELL, BUDGET = "triviaqa-ip-0.6", 0.01
VARIANTS = ("tuned", "unset", "ef8_4")


def cells(dataset):
    return [(CELL, BUDGET)] if dataset in DATASETS else []


def jobs(dataset, cell, budget, threads):
    return []


def out_dir(dataset, variant):
    return common.RUNS / RUN / dataset / f"{CELL}_b{BUDGET:g}_prox_{variant}" / "out"


def post(dataset, cell, budget, threads):
    steps = []
    for v in VARIANTS:
        out = out_dir(dataset, v)
        steps.append((f"{CELL}_prox_{v}", f"{common.PY} {HERE}/run_one.py --variant {v} --out {out}", str(out / "aker.json"), []))
    return steps


def expected(dataset, cell, budget):
    return [str(out_dir(dataset, v) / "aker.json") for v in VARIANTS]
