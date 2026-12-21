"""v04-graphbytes: why p moved from 0.55 (r09) to 1.0 (v02) on SPACEV 0.6, and the 36-byte graph charge on a rebuilt core.
v02 ran on a stale compiled core (the logged graph charge was 144 bytes per element in both runs). Every step is the r09 job of
a SPACEV cell (seed 0) run with the code of one commit and a core built from that commit's cachecore.cpp (see step.py); report.py
lists p, cached vectors, entries, hit rate, recall and graph bytes per element per step."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "v04-graphbytes"
DATASETS = ("spacev",)
CELL = "spacev-aker-0.6"
CELL_99 = "spacev-aker-0.99"
# (label, rev, cell, core of another commit)
STEPS = [
    ("e818dfe_0.6", "e818dfe", CELL, None),
    ("f4f0b7a_0.6", "f4f0b7a", CELL, None),
    ("0e4c782_0.6", "0e4c782", CELL, None),
    ("5b2daf6_0.6", "5b2daf6", CELL, None),
    ("dfaef5a_0.6", "dfaef5a", CELL, None),
    ("ca03df9_0.6", "ca03df9", CELL, None),
    ("head_0.6", "head", CELL, None),
    ("head_oldcore_0.6", "head", CELL, "dfaef5a"),
    ("head_0.99", "head", CELL_99, None),
]


def cells(dataset):
    return [(CELL, 0.01)] if dataset in DATASETS else []


def jobs(dataset, cell, budget, threads):
    return []


def root(dataset):
    return common.RUNS / RUN / dataset


def step(dataset, label, rev, cell, oldcore):
    out = root(dataset) / label
    cmd = f"{common.PY} scripts/rounds/{RUN}/step.py --label {label} --rev {rev} --cell {cell} --out {out}"
    if oldcore:
        cmd += f" --oldcore {oldcore}"
    return (label, cmd, str(out / "step.json"), [])


def post(dataset, cell, budget, threads):
    steps = [step(dataset, *s) for s in STEPS]
    report = root(dataset) / "report.md"
    steps.append(("report", f"{common.PY} scripts/rounds/{RUN}/report.py {root(dataset)} --out {report}", str(report), [str(report)]))
    return steps
