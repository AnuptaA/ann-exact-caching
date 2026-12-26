"""t05-tq-replay-best: anchored throughput replay of TriviaQA 0.99 at 1%: ReCal (ours@0.01) and the best QVCache full run
(qvcache@0.01), in one backend start, with the check file of p01e-latency and the v13 ReCal recording (p9zi-latency-v6-tq, the one the figure uses). The other arms of that
replay stand (same backend, clients, node cache and stream). Needs the timed recording of t04-tq-qv-best-timed."""
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "t05-tq-replay-best"
CELL = ("triviaqa-ip-0.99", 0.01)
SETTING = "D0.0025_m2_p0.9_r32x16_SEQUENTIAL_ALL"
STOP_ON_FAILURE = True
F01_ROUND = "p01e-latency"
V13_ROUND = "p9zi-latency-v6-tq"


def _f01():
    spec = importlib.util.spec_from_file_location("f01_latency", Path(__file__).parent.parent / F01_ROUND / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F01 = _f01()


def cells(dataset):
    return [CELL]


def jobs(dataset, cell, budget, threads):
    return []


def finals_root(dataset):
    """The p01e-latency outputs of the real run (a dry run reads them, and writes elsewhere)."""
    return Path(os.environ.get("RECAL_REAL_RUNS", "/data/runs/final")) / F01_ROUND / dataset


def v13_root(dataset):
    """The v13 ReCal recordings (the ones the throughput figure uses)."""
    return Path(os.environ.get("RECAL_REAL_RUNS", "/data/runs/final")) / V13_ROUND / dataset


def timed_path(cell, budget):
    return common.REPO / bs.qv_cell_dir(cell, budget) / "runs" / f"timed_{SETTING}.json"


def arms(dataset, cell, budget):
    ours = v13_root(dataset) / f"{cell}_b{budget:g}_ours" / "ogreedy.json"
    qv = timed_path(cell, budget)
    if not qv.exists():
        if not common.DRY:
            raise SystemExit(f"{qv}: the timed recording is missing (run t04-tq-qv-best-timed first)")
        qv = ours
    return [f"ours@{budget:g}={ours}", f"qvcache@{budget:g}={qv}"]


def post(dataset, cell, budget, threads):
    out = common.RUNS / RUN / dataset / f"{cell}_replay_best" / "replay.json"
    check = finals_root(dataset) / f"{cell}_nodes_check" / "nodes_check.json"
    args = ["replay", "--cell", cell, "--out", out, "--check", check] + sum([["--arm", a] for a in arms(dataset, cell, budget)], [])
    return [(f"{cell}_replay_best", F01.drv(*args), str(out), [])]


def expected(dataset, cell, budget):
    return []
