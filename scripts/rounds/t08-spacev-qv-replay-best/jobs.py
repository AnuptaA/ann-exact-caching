"""t08-spacev-qv-replay-best: anchored throughput replay of the SPACEV QVCache picks that changed in pbcd2-qvcache-retune.

Per cell one backend start with ours@<b> (the v13 recording the throughput figure uses, with its --k-deep) and qvcache@<b> (timed recording of the cell's current
final.json setting), for each budget in BUDGETS. The other arms of the p06b/p40 replays stand. Needs the timed recordings
written by pbcd2-qvcache-retune. Timed: run it with nothing else on the machine."""
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "t08-spacev-qv-replay-best"
BUDGETS = {"spacev-aker-0.6": (0.01, 0.1), "spacev-aker-0.99": (0.01, 0.1)}
STOP_ON_FAILURE = True
F01_ROUND = "p01e-latency"
V13_ROUND = {"spacev-aker-0.6": "p99zzs1-v6-spacev-latency", "spacev-aker-0.99": "p99zzs9-v6-spacev099-latency"}


def _f01():
    spec = importlib.util.spec_from_file_location("f01_latency", Path(__file__).parent.parent / F01_ROUND / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F01 = _f01()


def cells(dataset):
    if dataset != "spacev":
        return []
    return [(cell, budgets[0]) for cell, budgets in BUDGETS.items()]


def jobs(dataset, cell, budget, threads):
    return []


def finals_root(dataset):
    """The p01e-latency outputs of the real run (a dry run reads them, and writes elsewhere)."""
    return Path(os.environ.get("RECAL_REAL_RUNS", "/data/runs/final")) / F01_ROUND / dataset


def v13_root(dataset, cell):
    """The v13 ReCal recordings (the ones the throughput figure uses)."""
    return Path(os.environ.get("RECAL_REAL_RUNS", "/data/runs/final")) / V13_ROUND[cell] / dataset


def timed_path(cell, budget):
    """Needs RECAL_AKER_TAG=_pbcc2 (the folder of pbcd2-qvcache-retune); a dry run reads it too."""
    dry, common.DRY = common.DRY, False
    try:
        cell_dir = common.REPO / bs.qv_cell_dir(cell, budget)
    finally:
        common.DRY = dry
    final = cell_dir / "final.json"
    if not final.exists():
        return None
    return cell_dir / "runs" / f"timed_{json.loads(final.read_text())['setting']}.json"


def arms(dataset, cell):
    ours = []
    qvs = []
    for budget in BUDGETS[cell]:
        recording = v13_root(dataset, cell) / f"{cell}_b{budget:g}_ours" / "ogreedy.json"
        qv = timed_path(cell, budget)
        if qv is None or not qv.exists():
            if not common.DRY:
                raise SystemExit(f"{cell}@{budget:g}: the timed QVCache recording is missing: {qv}")
            qv = recording
        ours.append(f"ours@{budget:g}={recording}")
        qvs.append(f"qvcache@{budget:g}={qv}")
    return ours + qvs


def post(dataset, cell, budget, threads):
    out = common.RUNS / RUN / dataset / f"{cell}_replay_best" / "replay.json"
    check = finals_root(dataset) / f"{cell}_nodes_check" / "nodes_check.json"
    args = ["replay", "--cell", cell, "--out", out, "--check", check, "--k-deep", common.deep_for(cell)[0]] + sum([["--arm", a] for a in arms(dataset, cell)], [])
    return [(f"{cell}_replay_best", F01.drv(*args), str(out), [])]


def expected(dataset, cell, budget):
    return []
