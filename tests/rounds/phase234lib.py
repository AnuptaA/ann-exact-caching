"""Helpers of the f02, f03 and f04 round tests."""
import importlib.util
import json
import os
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)
sys.path.insert(0, str(REPO / "scripts" / "rounds"))

import common
from simulations.approximate_hits.online_sim import make_parser


def load_jobs(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_") + "_t", REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tuned_repo(tmp_path, monkeypatch, extra_variants=("_k100",)):
    """A repo folder with the tuned ef1 of every decision cell (and the k = 100 variant), and of every other budget of the plan
    (final variant only)."""
    monkeypatch.setattr(common, "REPO", tmp_path)
    tune = load_jobs("r01a-tune")
    deep = load_jobs("r04-deeplist")
    for dataset in common.CELLS:
        for cell, budget in tune.cells(dataset):
            names = ["", deep.variant(dataset)] + [deep.variant(dataset) + v for v in extra_variants]
            for name in names:
                f = tmp_path / common.tuning_file(cell, budget, name or None)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"stage1": {"ef": 16}}))
    plan = load_jobs("e01-tune-budgets")
    for dataset in common.CELLS:
        for cell, budget in plan.cells(dataset):
            f = tmp_path / common.tuning_file(cell, budget, deep.variant(dataset))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"stage1": {"ef": 16}}))


def parse(command):
    tokens = shlex.split(command)
    start = [i for i, t in enumerate(tokens) if t.endswith("online_sim.py")][0] + 1
    return make_parser().parse_args(tokens[start:])
