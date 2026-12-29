"""u160-qvcache-replay-medrag: throughput replay at MedRAG 0.1% of DiskANN alone, ReCal (u157 run) and QVCache at the kept setting.

u159 timed DiskANN alone and QVCache (kept setting) for latency, but its replay stopped: the driver takes the warm-up from the first
recorded arm, which must be a ReCal run. The ReCal arm of u157 comes first here, so the warm-up is the one of the earlier replays."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "u160-qvcache-replay-medrag"
U157 = "u157-recal-state-timed-medrag4"
U159 = "u159-qvcache-retime-medrag"
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
CELL = "medrag-ip-100k"
BUDGET = 0.001


def _load_p9zza():
    path = Path(__file__).parent.parent / "p9zza-latency-v6" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p9zza_u160", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._M.RUN = RUN
    return mod


P01 = _load_p9zza()._M


def cells(dataset):
    return [(CELL, BUDGET)] if dataset == "medrag" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    old = common.RUNS / U157 / dataset / f"{CELL}_b{BUDGET:g}_ours" / "ogreedy.json"
    qv = common.RUNS / U159 / dataset / f"{CELL}_b{BUDGET:g}_qvcache_timed" / "timed.json"
    arms = ["none", f"ours@{BUDGET:g}={old}", f"qvcache@{BUDGET:g}={qv}"]
    name, cmd, out, _ = P01.replay_step(dataset, f"{CELL}_replay", CELL, arms)
    root = P01.root(dataset)
    summary = root / f"{CELL}_summary" / "summary.json"
    cmd_sum = (f"{common.PY} scripts/rounds/{U159}/summary.py {common.RUNS / U159 / dataset} {CELL} {BUDGET:g} {summary} "
               f"{out}")
    return [(name, f"{common.PY} scripts/rounds/replay_present.py {cmd}", str(out), []),
            (f"{CELL}_summary", cmd_sum, str(summary), [])]


def expected(dataset, cell, budget):
    return [f"{CELL}_replay/replay.json", f"{CELL}_summary/summary.json"]
