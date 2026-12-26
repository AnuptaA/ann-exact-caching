import json
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


@pytest.fixture
def jobs(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    return lib.load_jobs("pbc8b-recal-state-budget")


def fake_run(k=10):
    log = [dict(n=1000, served=400, aux_bytes=dict(scoring_set=500), charged_bytes=dict(a=1000.0, b=500.0)),
           dict(n=1000, served=300, aux_bytes=dict(scoring_set=800), charged_bytes=dict(a=2000.0, b=500.0))]
    return dict(log=log, args=dict(k=k))


def test_design_state_is_max_over_batches(jobs):
    st = jobs.design_state(fake_run(), 100)
    assert st["answers"] == 700 * 10 * 8
    assert st["miss_vectors"] == 700 * 100
    assert st["scoring_set"] == 800
    assert st["total"] == 700 * 80 + 70000 + 800
    assert jobs.charged_bytes(fake_run()) == 2500.0


def test_reduced_budget_subtracts_state(jobs):
    assert jobs.reduced_budget(0.003, 1_672_000, "spacev") == pytest.approx(0.003 - 1_672_000 / 1e9)


def test_only_budget_and_out_change(jobs, monkeypatch, tmp_path):
    class Src:
        @staticmethod
        def jobs(dataset, cell, budget, threads):
            return [("c_b0.003_s0", ["preset=final-v6", "budget=0.003", "core_ef1=16", "out=/old/c_b0.003_s0", "seed=0"])]

    run = tmp_path / "src" / "p96-v6-newbudgets" / "spacev" / "c_b0.003_s0"
    run.mkdir(parents=True)
    (run / "ogreedy.json").write_text(json.dumps(fake_run()))
    monkeypatch.setattr(jobs, "ORIG_RUNS", tmp_path / "src")
    monkeypatch.setattr(jobs, "source_module", lambda rnd: Src)
    monkeypatch.setattr(jobs, "SOURCES", {("c", 0.003): "p96-v6-newbudgets"})
    monkeypatch.setattr(common, "RUNS", tmp_path / "new")
    (name, sets), = jobs.jobs("spacev", "c", 0.003, 1)
    assert name == "c_b0.003_s0"
    assert sets[0] == "preset=final-v6" and "core_ef1=16" in sets and "seed=0" in sets
    reduced = float(next(s for s in sets if s.startswith("budget=")).split("=")[1])
    assert reduced == pytest.approx(0.003 - jobs.design_state(fake_run(), 100)["total"] / 1e9)
    assert next(s for s in sets if s.startswith("out=")).startswith(f"out={tmp_path / 'new'}")


def test_cells_and_post(jobs):
    assert len(jobs.cells("spacev")) == 4 and jobs.cells("laion") == []
    assert jobs.cells("medrag") == [("medrag-ip-100k", 0.0003)]
    assert jobs.post("spacev", "spacev-aker-0.6", 0.003, 1)[0][0] == "spacev-aker-0.6_b0.003_report"
