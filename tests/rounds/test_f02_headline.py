import json

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def test_headline_matrix_and_commands(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p02-headline")
    counts = {"spacev": 2 * (3 + 1), "triviaqa": 2 * (3 + 1), "laion": 3 + 3, "medrag": 3 + 2}
    for dataset, n in counts.items():
        jobs = [j for cell, b in run.cells(dataset) for j in run.jobs(dataset, cell, b, 8)]
        assert len(jobs) == n
        assert all(b != 1.0 for _, b in run.cells(dataset))
        for name, sets in jobs:
            a = lib.parse(common.run_command(sets))
            assert a.core_shell_code == "pq" and a.f == 0.99 and a.shell_balls == 30 and a.R == 100
            assert a.max_ball_k == 50 and a.backend_target == "0.95" and a.max_queries is None
    assert run.cells("medrag")[0] == ("medrag-ip-100k", 0.001)


@pytest.mark.real_tuning
def test_every_budget_reads_its_own_tuned_ef1_and_a_missing_file_stops(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p02-headline")
    variant = run.DEEP.variant("laion")
    for budget, ef in ((0.01, 16), (0.1, 128), (0.003, 32)):
        f = tmp_path / common.tuning_file("rc-diffusiondb", budget, variant)
        f.write_text(json.dumps({"stage1": {"ef": ef}}))
    got = {b: lib.parse(common.run_command(run.jobs("laion", "rc-diffusiondb", b, 8)[0][1])).core_ef1 for b in (0.01, 0.1, 0.003)}
    assert got == {0.01: 16, 0.1: 128, 0.003: 32}
    (tmp_path / common.tuning_file("rc-diffusiondb", 0.03, variant)).unlink()
    with pytest.raises(SystemExit):
        run.jobs("laion", "rc-diffusiondb", 0.03, 8)


def test_e01_covers_every_budget_of_f01_and_f02():
    f01 = lib.load_jobs("p01e-latency")
    f02 = lib.load_jobs("p02-headline")
    e01 = lib.load_jobs("e01-tune-budgets")
    for dataset in common.CELLS:
        planned = set(e01.cells(dataset))
        assert set(f02.cells(dataset)) == planned and set(f01.cells(dataset)) == planned


def test_e01_tunes_only_missing_budgets_with_the_final_variant(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "REPO", tmp_path)
    e01 = lib.load_jobs("e01-tune-budgets")
    name = e01.final_variant("spacev")[0]
    assert name == "native_m16" and e01.final_variant("laion")[0] == "f32_m16"
    done = tmp_path / common.tuning_file("spacev-aker-0.6", 0.01, name)
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    assert e01.jobs("spacev", "spacev-aker-0.6", 0.01, 4) == [] and e01.post("spacev", "spacev-aker-0.6", 0.01, 4) == []
    (job, sets), = e01.jobs("spacev", "spacev-aker-0.6", 0.1, 4)
    a = lib.parse(common.run_command(["preset=final"] + sets))
    assert a.budget == 0.1 and a.pool_dtype == "native" and a.graph_m == 16 and a.max_queries == 21000
    (step, cmd, out, keep), = e01.post("spacev", "spacev-aker-0.6", 0.1, 4)
    assert "--budget 0.1" in cmd and "--graph-m 16" in cmd and out == common.tuning_file("spacev-aker-0.6", 0.1, name)
    assert "e01-tune-budgets" < "p01e-latency"


def test_dry_mode_and_expected_files(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p02-headline")
    cells, jobs = common.dry_trim(run.cells("laion"), lambda c, b: run.jobs("laion", c, b, 8))
    assert cells == [("rc-diffusiondb", 0.01)] and len(jobs) == 1
    assert "ogreedy.json" in " ".join(run.expected("laion", "rc-diffusiondb", 0.01))
    assert len(run.expected("laion", "rc-diffusiondb", 0.01)) == 12
