"""p65-tq-qv-timed: the QVCache timed step of the TriviaQA cells at the 0.3% and 3% budgets, on the timed instance, with the settings
that the peer instances tuned in p64-qvcache-newbudgets (as p06e-tq-replay does for p04-qvcache). Publish it once the peers have
finished: a missing peer setting makes the step wait."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common
import newbudgets

P04 = newbudgets.load("p04-qvcache")
RUN = "p65-tq-qv-timed"
PEER_ROUND = "p64-qvcache-newbudgets"
PEER = f"{common.PY} scripts/rounds/peer.py"
WAIT_MINUTES = 24 * 60
cells = newbudgets.cells


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    key = f"{cell}_b{budget:g}"
    d = bs.qv_cell_dir(cell, budget)
    marker = f"{d}/TIMED"
    wait = 0 if common.DRY else WAIT_MINUTES
    fetch = f"RECAL_PEER_ROUND={PEER_ROUND} {PEER} fetch-qv {cell} {budget:g} --wait-minutes {wait}"
    timed = (f"{bs.qv_env(10, bs.QV_TIMED_CPUSET)} {P04.SIM}/qv_det_final.py {cell}:{budget:g} --workers 1 --timed"
             f"{P04.final_args(bs.T0)} && touch {marker}")
    return [P04.post_build(), P04.pipeline(dataset, cell, budget, 10)[0],
            (f"{key}_timed_peerfetch", fetch, str(d / "final.json"), []),
            (f"{key}_timed", timed, marker, [])]


def expected(dataset, cell, budget):
    return []
