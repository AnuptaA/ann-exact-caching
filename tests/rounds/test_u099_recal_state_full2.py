import json

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


@pytest.fixture
def jobs(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", False)
    mod = lib.load_jobs("u099-recal-state-full2")
    monkeypatch.setattr(mod, "FIRST_RUNS", tmp_path)
    return mod


def write_run(tmp_path, name, charged, state_total_miss=0):
    log = [dict(n=1000, served=500, aux_bytes=dict(cand_ids=state_total_miss, scoring_set=0, cal_labels=0, credits=0),
                charged_bytes=dict(a=charged))]
    d = tmp_path / "u098-recal-state-full" / "spacev" / name
    d.mkdir(parents=True)
    (d / "ogreedy.json").write_text(json.dumps(dict(log=log)))


def test_cell_excess_is_max_over_seeds(jobs, tmp_path):
    cell, b = "spacev-aker-0.99", 0.01
    for s, ch in enumerate((9_000_000, 10_100_000, 9_500_000)):
        write_run(tmp_path, f"{cell}_b{b:g}_s{s}", ch)
    # state per run = 500 misses x 100 bytes = 50,000
    assert jobs.cell_excess("spacev", cell, b) == pytest.approx(10_100_000 + 50_000 - 10_000_000)


def test_cell_within_m_is_not_rerun(jobs, tmp_path):
    cell, b = "spacev-aker-0.99", 0.01
    for s in range(3):
        write_run(tmp_path, f"{cell}_b{b:g}_s{s}", 9_000_000)
    assert jobs.cell_excess("spacev", cell, b) < 0


def test_second_budget_goes_lower_by_excess_and_margin(jobs):
    first = jobs.B.reduced_budget("spacev-aker-0.99", 0.01, "spacev")
    new = jobs.second_budget("spacev", "spacev-aker-0.99", 0.01, 20_000)
    assert new == pytest.approx(first - (20_000 + 0.005 * 10_000_000) / 1e9)
