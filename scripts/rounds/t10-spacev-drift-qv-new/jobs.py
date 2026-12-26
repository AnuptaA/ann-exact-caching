"""t10-spacev-drift-qv-new: SPACEV 0.6 drift (multishift, 1%) with QVCache at the setting of pbcd2-qvcache-retune. One QVCache drift
run, then a two-arm replay: ours_debt (the p99zzs2 recording, as the anchor) and the new qvcache arm, with the options of the
p99zzs2 replay (16 clients, 8 DiskANN processes, --k-deep from deep_for, stream multishift). The other arms of that replay stand.
Needs RECAL_AKER_TAG=_pbcc2 (the retune folder). Timed: run it with nothing else on the machine."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import baselines
import common
import v6rounds

RUN = "t10-spacev-drift-qv-new"
CELL = ("spacev-aker-0.6", 0.01)
ANCHOR_ROUND = "p99zzs2-v6-spacev-drift-replay"
STREAM = "multishift"
P12 = v6rounds.load("p12-drift")
STOP_ON_FAILURE = True


def cells(dataset):
    return [CELL] if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def anchor(dataset, cell):
    root = Path(os.environ.get("RECAL_FINAL_RUNS", "/data/runs/final"))
    return root / ANCHOR_ROUND / dataset / f"{cell}_drift_debt_timed_s0" / "ogreedy.json"


def qv_command(dataset, cell, budget, out):
    """The retune folder is read as it is on a dry run too, so the dry run checks the real setting."""
    dry, common.DRY = common.DRY, False
    try:
        queries = P12.DRY_QUERIES if dry else 0
        return baselines.qv_drift_command(cell, budget, STREAM, out, None, f"{common.RES}/online/{cell}",
                                          f"{common.RES}/backends/{cell}/diskann.npz", queries, timed=True)
    finally:
        common.DRY = dry


def post(dataset, cell, budget, threads):
    qv_name = f"{cell}_qvcache_timed"
    qv_out = common.RUNS / RUN / dataset / qv_name
    qv = qv_out / "runs" / "qv.json"
    replay_out = common.RUNS / RUN / dataset / f"{cell}_replay" / "replay.json"
    arms = [f"ours_debt={anchor(dataset, cell)}", f"qvcache={qv}"]
    n = P12.DRY_REPLAY_N if common.DRY else 1000000
    replay = baselines.replay_command(cell, STREAM, arms, common.deep_for(cell)[0], replay_out, n)
    return [(qv_name, qv_command(dataset, cell, budget, qv_out), str(qv), []),
            (f"{cell}_replay", replay, str(replay_out), [])]


def expected(dataset, cell, budget):
    return []
