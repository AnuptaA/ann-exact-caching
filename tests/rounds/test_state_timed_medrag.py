import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"
CELL = "medrag-ip-100k"


@pytest.fixture
def repo(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_") + "_t", ROUNDS / name / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_steps_and_budgets(repo):
    new = load("u133-recal-state-timed-medrag")
    old = load("p9zza-latency-v6")
    steps = new.post("medrag", CELL, 0.001, 16)
    assert [s[0] for s in steps] == [
        f"{CELL}_base_ref", f"{CELL}_reference", f"{CELL}_b0.0003_ours", f"{CELL}_b0.001_ours", f"{CELL}_replay_ours"]
    assert "enforce" in steps[1][1] and "p01e-latency" in steps[0][1]
    base_lat = old.old_root("medrag") / f"{CELL}_base" / old._M.DEEP_LAT
    for step, tune, reduced in ((steps[2], 0.0003, "0.000254754"), (steps[3], 0.001, "0.000938021")):
        ref = old.ours_step("medrag", f"{CELL}_b{tune:g}_ours", CELL, tune, base_lat, 16, tune)
        got, want = step[1].split(), ref[1].split()
        assert len(got) == len(want)
        other = [(a, b) for a, b in zip(got, want) if a != b and "u133" not in a]
        assert [a for a, _ in other] == [reduced]
    replay = steps[4][1]
    assert "--node-budget 0.001" in replay and "--arm none" in replay and "ours@0.001=" in replay
    assert "p01e-latency" in replay
