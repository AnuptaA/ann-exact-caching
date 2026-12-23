import json

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

from roundlib import fake_repo, load_jobs  # isort: skip

import common

run = load_jobs("p37-tq-lance-spacev")


def test_latency_entry_precedes_the_budgets_of_each_cell(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    cells = run.cells("triviaqa")
    assert len(cells) == 6
    for first in (0, 3):
        assert cells[first][0].startswith(run.LATENCY)
        assert cells[first][0][len(run.LATENCY):] == cells[first + 1][0] == cells[first + 2][0]
    assert run.jobs("triviaqa", cells[0][0], cells[0][1], 4) == []
    assert run.expected("triviaqa", cells[0][0], cells[0][1]) == []


def test_latency_steps_have_their_own_markers_and_host_record(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    cell, budget = run.cells("triviaqa")[0]
    steps = run.post("triviaqa", cell, budget, 4)
    names = [s[0] for s in steps]
    real = cell[len(run.LATENCY):]
    assert names == [f"{real}_lance_latency", f"{real}_lance_depth", f"{real}_lance_host", f"{real}_lance_files"]
    assert all("backend_s50_lat" not in s[2] for s in steps)
    assert "lance_backend.py latency" in steps[0][1] and "lance_depth_latency.py" in steps[1][1]
    assert common.LATENCY_PROVENANCE in steps[2][1]
    assert "LANCE_INSTANCE_ROLE=1" in steps[0][1] and run.LANCE_PY in steps[0][1]


def test_round_runs_under_its_own_name():
    assert run.RUN == "p37-tq-lance-spacev" == run.P13.RUN
