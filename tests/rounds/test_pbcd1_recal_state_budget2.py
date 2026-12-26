import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


@pytest.fixture
def jobs(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    return lib.load_jobs("pbcd1-recal-state-budget2")


def fake_run(budget_vec, miss=700):
    log = [dict(n=1000, served=1000 - miss, aux_bytes=dict(scoring_set=0), charged_bytes=dict(a=900_000.0))]
    return dict(log=log, args=dict(k=10), og_log=[dict(aux=dict(budget_vec=budget_vec))])


def test_over_budget_seed_shrinks_by_overage_and_margin(jobs):
    run = fake_run(9_000, miss=700_000)
    n_db, vb = jobs.GEOMETRY["spacev"]
    state = jobs.design_state(run, 100)["total"]
    over = 900_000 + state - 0.001 * n_db * vb
    assert over > 0
    got = jobs.second_budget(0.001, run, "spacev")
    assert got == pytest.approx(9_000 / n_db - over / (n_db * vb) - jobs.MARGIN * 0.001)


def test_seed_within_budget_keeps_first_budget(jobs):
    n_db = jobs.GEOMETRY["spacev"][0]
    run = fake_run(5_000, miss=1)
    assert jobs.second_budget(0.01, run, "spacev") == pytest.approx(5_000 / n_db)


def test_pbcd4_runs_only_seed_0_from_the_pbcd1_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", False)
    mod = lib.load_jobs("pbcd4-recal-state-budget3")

    class Src:
        @staticmethod
        def jobs(dataset, cell, budget, threads):
            return [(f"c_b0.0003_s{s}", [f"budget={budget}", f"out=/old/s{s}"]) for s in range(3)]

    monkeypatch.setattr(mod.P.B, "source_module", lambda rnd: Src)
    monkeypatch.setattr(mod.P.B, "ORIG_RUNS", tmp_path)
    run = tmp_path / "pbcd1-recal-state-budget2" / "medrag" / "c_b0.0003_s0"
    run.mkdir(parents=True)
    (run / "ogreedy.json").write_text(__import__("json").dumps(fake_run(9_000, miss=700_000)))
    monkeypatch.setattr(mod.P, "GEOMETRY", {"medrag": (1_000_000, 100)})
    monkeypatch.setattr(mod.P, "SOURCES", {("c", 0.0003): "x"})
    monkeypatch.setattr(common, "RUNS", tmp_path / "new")
    out = mod.jobs("medrag", "c", 0.0003, 1)
    assert [n for n, _ in out] == ["c_b0.0003_s0"]
    assert f"out={tmp_path / 'new' / 'pbcd4-recal-state-budget3'}" in out[0][1][1]
