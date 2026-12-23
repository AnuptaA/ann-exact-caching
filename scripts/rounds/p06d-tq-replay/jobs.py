"""p06d-tq-replay: p06b-replay on TriviaQA with the QVCache timed step run here on settings tuned by other instances.

Per cell and budget: wait for and fetch the peer's QVCache setting (p04-qvcache on triviaqa2 or triviaqa-medrag), build
the cell file, time QVCache once (same step as p04-qvcache), then the p06b replay once both budgets of the cell have a
timed recording. Needs p03c-aker-timed and p01e-latency results on this instance."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common


def _load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P04 = _load("p04-qvcache")
P06B = _load("p06b-replay")
RUN = "p06d-tq-replay"
P06B.RUN = RUN      # the replay and its manifest are written under this round, which is what syncs to S3
PEER = f"{common.PY} scripts/rounds/peer.py"
WAIT_MINUTES = 3 * 24 * 60
cells = P06B.cells


def jobs(dataset, cell, budget, threads):
    return []


def qv_steps(cell, budget):
    key = f"{cell}_b{budget:g}"
    d = bs.qv_cell_dir(cell, budget)
    marker = f"{d}/TIMED"
    c = f"{cell}:{budget:g}"
    wait = 0 if common.DRY else WAIT_MINUTES
    fetched = d / "final.json"      # the cell step comes first: it resets a cell folder whose stamp differs
    return [
        P04.pipeline("triviaqa", cell, budget, 10)[0],
        (f"{key}_timed_peerfetch", f"{PEER} fetch-qv {cell} {budget:g} --wait-minutes {wait}", str(fetched), []),
        (f"{key}_timed", f"{bs.qv_env(10, bs.QV_TIMED_CPUSET)} {P04.SIM}/qv_det_final.py {c} --workers 1 --timed"
                         f"{P04.final_args(bs.T0)} && touch {marker}", marker, []),
    ]


def post(dataset, cell, budget, threads):
    return [P04.post_build()] + qv_steps(cell, budget) + P06B.post(dataset, cell, budget, threads)


def expected(dataset, cell, budget):
    return P06B.expected(dataset, cell, budget)
