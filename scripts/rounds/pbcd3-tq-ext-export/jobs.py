"""pbcd3-tq-ext-export: the setting and run arguments of the TriviaQA 0.99 / 0.3% extended confirm (pbcc2-qvcache-retune), for the
timed instance. Reads files the confirm already wrote; runs nothing else."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "pbcd3-tq-ext-export"
CELL = ("triviaqa-ip-0.99", 0.003)
STOP_ON_FAILURE = True


def cells(dataset):
    return [CELL]


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    key = f"{cell}_b{budget:g}_extexport"
    out = common.RUNS / RUN / dataset / key / "ext_args.json"
    cmd = f"{common.PY} scripts/rounds/{RUN}/export.py --cell {cell} --budget {budget:g} --out {out}"
    return [(key, cmd, str(out), [str(out)])]


def expected(dataset, cell, budget):
    return []
