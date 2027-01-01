"""u253-v14-timed-laion-split10: ReCal timed at LAION 10% memory shares 1/4, 1/2 and 3/4, state counted.

Budget rule of the 1% split in u213: share minus 1.05 x the complete state of the stored u163 run at that share, over M.
Misses are charged the deep latency of u163's node cache at the complement of the share (u163_commands.json holds the stored
commands). Steps run one at a time between two DiskANN-alone throughput anchors (recorded, flagged at 3%)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import rerun_v14 as rv
import tpnew

RUN = "u253-v14-timed-laion-split10"
STOP_ON_FAILURE = False
DATASET = "laion"
CELL = "rc-diffusiondb"
ANCHOR_N = 10000
STORED = json.loads((Path(__file__).parent / "u163_commands.json").read_text())


def entries():
    return [dict(job=e["job"], command=e["command"], lat=e["lat"], timed=True, dir=DATASET, new_budget=e["budget"])
            for e in STORED.values()]


def cells(dataset):
    return [(CELL, 0.1)] if dataset == DATASET else []


def jobs(dataset, cell, budget, threads):
    return []


def anchor_steps(tag):
    root = tpnew.root(RUN, DATASET)
    check = root / f"{CELL}_nodes_check" / "nodes_check.json"
    out = root / f"{CELL}_anchor_{tag}" / "replay.json"
    report = root / f"{CELL}_anchor_report_{tag}" / "anchor.json"
    n = 1000 if common.DRY else ANCHOR_N
    args = ["replay", "--cell", CELL, "--out", out, "--check", check, "--arm", "none", "--n", n]
    return [(f"{CELL}_anchor_{tag}", f"{common.PY} {tpnew.REPLAY_RUNNER} {tpnew.drv_cmd(args)}", str(out), []),
            (f"{CELL}_anchor_report_{tag}", f"{common.PY} scripts/rounds/tpnew.py anchor {out} {CELL} {report}", str(report), [])]


def post(dataset, cell, budget, threads):
    checked = sorted({b for (c, b) in tpnew.RECAL if c == CELL})
    steps = [tpnew.check_step(RUN, DATASET, CELL, checked)] + anchor_steps("start")
    steps += [rv.step_of(RUN, e) for e in entries()]
    return steps + anchor_steps("end")


def expected(dataset, cell, budget):
    files = [f"{CELL}_nodes_check/nodes_check.json"]
    for tag in ("start", "end"):
        files += [f"{CELL}_anchor_{tag}/replay.json", f"{CELL}_anchor_report_{tag}/anchor.json"]
    return files + [f"{e['job']}/ogreedy.json" for e in entries()]
