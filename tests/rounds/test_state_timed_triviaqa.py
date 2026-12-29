import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"
CELL = "triviaqa-ip-0.6"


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


def test_timed_step_differs_from_p9zj_only_in_budget(repo):
    new = load("u131-recal-state-timed-triviaqa")
    old = load("p9zj-newbudgets-v6-tq")
    steps = new.post("triviaqa", CELL, 0.003, 16)
    assert [s[0] for s in steps] == [f"{CELL}_base_ref", f"{CELL}_reference", f"{CELL}_b0.003_ours"]
    assert "p01e-latency" in steps[0][1] and "enforce" in steps[1][1]
    base_lat = old.base_lat("triviaqa", CELL)
    ref = old.P01.ours_step("triviaqa", f"{CELL}_b0.003_ours", CELL, 0.003, base_lat, 16, 0.003)
    got, want = steps[2][1].split(), ref[1].split()
    assert len(got) == len(want)
    diff = [(a, b) for a, b in zip(got, want) if a != b]
    other = [d for d in diff if "u131" not in d[0]]
    assert other == [("0.00282009", "0.003")]
