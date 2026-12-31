"""Throughput replays at the new budgets: arm order, step lists of the anchor and replay rounds, anchor and summary files."""
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")
sys.path.insert(0, str(REPO / "scripts" / "rounds"))

import tpnew


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_arm_order_has_recal_first_and_best_baseline_next():
    assert tpnew.arm_order("spacev-aker-0.6", "0.003") == ["ours", "proximity", "aker", "qvcache"]
    assert tpnew.arm_order("medrag-ip-100k", "0.0003") == ["ours", "aker", "proximity"]


def test_every_point_has_recordings_defined():
    for cell, budget in tpnew.RECAL:
        assert (cell, budget, "aker") in tpnew.BASELINE and (cell, budget, "proximity") in tpnew.BASELINE


def test_anchor_round_steps():
    mod = load("u168-throughput-anchor-spacev")
    cell, budget = mod.cells("spacev")[0]
    names = [s[0] for s in mod.post("spacev", cell, budget, 4)]
    assert names == [f"{cell}_nodes_check", f"{cell}_anchor", f"{cell}_anchor_report", f"{cell}_b0.003_arms", f"{cell}_b0.03_arms"]


def test_replay_round_runs_recal_first_and_leaves_none_out():
    mod = load("u169-throughput-replay3-spacev")
    cell, budget = mod.cells("spacev")[0]
    arms, replay, summary = mod.post("spacev", cell, budget, 4)
    cmd = replay[1]
    assert "--arm none" not in cmd and "--node-budget 0.03" in cmd
    assert cmd.index("--arm ours@0.03") < cmd.index("--arm proximity@0.03") < cmd.index("--arm aker@0.03")


def test_anchor_and_summary_files(tmp_path):
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps([{"arm": "none", "qps": 90.0, "hit_rate": 0.0, "wall_s": 10}]))
    tpnew.anchor(replay, "spacev-aker-0.6", tmp_path / "anchor.json")
    assert json.loads((tmp_path / "anchor.json").read_text())["reuse_stored"] is True
    replay.write_text(json.dumps([{"arm": "ours@0.03", "qps": 120.0, "hit_rate": 0.2, "wall_s": 60},
                                  {"arm": "aker@0.03", "qps": 130.0, "hit_rate": 0.05, "wall_s": 60}]))
    tpnew.summary(replay, "spacev-aker-0.6", "0.03", tmp_path / "summary.json")
    out = json.loads((tmp_path / "summary.json").read_text())
    assert out["recal_behind"] == ["aker@0.03"] and out["alone_source"] == "stored"


def test_replay_with_only_ours_leaves_out_baselines_and_node_arm():
    mod = load("u233-v14-replay-triviaqa2-b2")
    for cell, budget in mod.cells("triviaqa"):
        steps = {s[0]: s[1] for s in mod.post("triviaqa", cell, budget, 4)}
        replay = next(v for k, v in steps.items() if k.endswith("_replay"))
        assert "--arm ours@" in replay and "--node-budget" not in replay and "--arm none" not in replay
        assert "aker@" not in replay and "proximity@" not in replay and "qvcache@" not in replay
        assert "--retime" not in steps[f"{cell}_b{budget:g}_arms"]
