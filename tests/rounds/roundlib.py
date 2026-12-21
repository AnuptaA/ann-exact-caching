"""Helpers of the f05 and f06 round tests."""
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
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_repo(tmp_path, monkeypatch, tuned=True, latency=()):
    """A repo folder with tuned ef1 for every cell, optional baseline settings and latency files."""
    monkeypatch.setattr(common, "REPO", tmp_path)
    tune = load_jobs("r01a-tune")
    for dataset in common.CELLS:
        for cell, budget in tune.cells(dataset):
            for name, _, _ in tune.variants(dataset) + [("", 0, "")]:
                f = tmp_path / common.tuning_file(cell, budget, name or None)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"stage1": {"ef": 16}}))
    if tuned:
        import baselines

        f = tmp_path / baselines.TUNED
        f.parent.mkdir(parents=True, exist_ok=True)
        keys = {f"{cell}|{budget:g}": baselines.DEFAULTS for d in common.CELLS for cell, budget in tune.cells(d)}
        f.write_text(json.dumps(keys))
    for path in latency:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(b"")


def parse(command):
    """The online_sim namespace of a run command (an environment prefix is allowed)."""
    tokens = shlex.split(command)
    start = [i for i, t in enumerate(tokens) if t.endswith("online_sim.py")][0] + 1
    return make_parser().parse_args(tokens[start:])
