import json

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

from roundlib import fake_repo, load_jobs  # isort: skip

import baseline_settings as bs
import common

run = load_jobs("p40-qv-replay-10pct")


def test_two_cells_at_ten_percent_on_spacev_only(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    assert run.cells("spacev") == [("spacev-aker-0.6", 0.1), ("spacev-aker-0.99", 0.1)]
    assert run.cells("laion") == []


def test_replay_has_none_and_qvcache_even_when_the_target_is_missed(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    cell, budget = run.cells("spacev")[0]
    d = tmp_path / bs.qv_cell_dir(cell, budget)
    (d / "runs").mkdir(parents=True)
    (d / "final.json").write_text(json.dumps({"setting": "s1", "meets_target_fresh": False}))
    (d / "runs" / "timed_s1.json").write_text("{}")
    (name, cmd, marker, keep), = run.post("spacev", cell, budget, 4)
    assert name == f"{cell}_replay_qv10" and marker.endswith("replay.json")
    assert "--arm none" in cmd and "--arm qvcache@0.1=" in cmd and "timed_s1.json" in cmd
    assert "p40-qv-replay-10pct" in marker
    assert cmd.index("--arm ours@0.1=") < cmd.index("--arm qvcache@0.1=")


def test_missing_recording_stops_the_round(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    cell, budget = run.cells("spacev")[0]
    d = tmp_path / bs.qv_cell_dir(cell, budget)
    d.mkdir(parents=True)
    (d / "final.json").write_text(json.dumps({"setting": "s1"}))
    with pytest.raises(SystemExit):
        run.post("spacev", cell, budget, 4)
