"""t04-tq-qv-best-timed: single-client QVCache latency of the best full-stream run of TriviaQA 0.99 at 1% (an uncapped run of the
original tuning that beats the reported capped setting). The run's arguments come from its full-stream file in S3; the timed step
is the one of p04-qvcache."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common
import newbudgets

P04 = newbudgets.load("p04-qvcache")
RUN = "t04-tq-qv-best-timed"
CELL = ("triviaqa-ip-0.99", 0.01)
SETTING = "D0.0025_m2_p0.9_r32x16_SEQUENTIAL_ALL"
SUFFIX = "_best"
SRC_LABEL = "laion"
STOP_ON_FAILURE = True
PEER = f"{common.PY} scripts/rounds/peer.py"


def cells(dataset):
    return [CELL]


def jobs(dataset, cell, budget, threads):
    return []


def src_uri(cell, budget):
    return f"{common.S3.rsplit('/runs/', 1)[0]}/runs/final/qvcache-results/{SRC_LABEL}/{cell}/b{budget:g}/runs/full_{SETTING}.json"


def post(dataset, cell, budget, threads):
    key = f"{cell}_b{budget:g}"
    d = bs.qv_cell_dir(cell, budget)
    marker = f"{d}/TIMED{SUFFIX}"
    final = d / f"final{SUFFIX}.json"
    fetch = f"{PEER} fetch-run {cell} {budget:g} {SETTING} {src_uri(cell, budget)} {SUFFIX}"
    timed = (f"{bs.qv_env(10, bs.QV_TIMED_CPUSET)} {P04.SIM}/qv_det_final.py {cell}:{budget:g} --workers 1 --timed "
             f"--out-suffix {SUFFIX}{P04.final_args(bs.T0)} && touch {marker}")
    steps = [P04.post_build(), P04.pipeline(dataset, cell, budget, 10)[0], (f"{key}_runfetch", fetch, str(final), [str(final)])]
    if not common.DRY:
        steps.append((f"{key}_timed", timed, marker, []))
    return steps


def expected(dataset, cell, budget):
    return []
