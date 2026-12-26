"""s1-tq-qv-ext-timed: single-client QVCache latency of the TriviaQA 0.99 / 0.3% setting found by the extended confirm of
pbcc2-qvcache-retune on the peer. Fetches the setting from pbcd3-tq-ext-export, then runs the timed step as p65-tq-qv-timed does."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common
import newbudgets

P04 = newbudgets.load("p04-qvcache")
RUN = "s1-tq-qv-ext-timed"
PEER_ROUND = "pbcd3-tq-ext-export"
SUFFIX = "_ext"
CELL = ("triviaqa-ip-0.99", 0.003)
STOP_ON_FAILURE = True
PEER = f"{common.PY} scripts/rounds/peer.py"


def cells(dataset):
    return [CELL]


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    key = f"{cell}_b{budget:g}"
    d = bs.qv_cell_dir(cell, budget)
    marker = f"{d}/TIMED{SUFFIX}"
    final = d / f"final{SUFFIX}.json"
    wait = 0 if common.DRY else 60
    fetch = f"RECAL_PEER_SUFFIX={SUFFIX} RECAL_PEER_ROUND={PEER_ROUND} {PEER} fetch-qv {cell} {budget:g} --wait-minutes {wait}"
    timed = (f"{bs.qv_env(10, bs.QV_TIMED_CPUSET)} {P04.SIM}/qv_det_final.py {cell}:{budget:g} --workers 1 --timed "
             f"--out-suffix {SUFFIX}{P04.final_args(bs.T0)} && touch {marker}")
    steps = [P04.post_build(), P04.pipeline(dataset, cell, budget, 10)[0], (f"{key}_peerfetch", fetch, str(final), [str(final)])]
    if not common.DRY:
        steps.append((f"{key}_timed", timed, marker, []))
    return steps


def expected(dataset, cell, budget):
    return []
