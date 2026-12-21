import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def test_headline_matrix_and_commands(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p02-headline")
    counts = {"spacev": 2 * 2 * 2, "triviaqa": 2 * 2 * 2, "laion": 4 * 2, "medrag": 3 * 2}
    for dataset, n in counts.items():
        jobs = [j for cell, b in run.cells(dataset) for j in run.jobs(dataset, cell, b, 8)]
        assert len(jobs) == n
        assert all(b != 1.0 for _, b in run.cells(dataset))
        for name, sets in jobs:
            a = lib.parse(common.run_command(sets))
            assert a.core_shell_code == "pq" and a.f == 0.99 and a.shell_balls == 30 and a.R == 100
            assert a.max_ball_k == 50 and a.backend_target == "0.95" and a.max_queries is None
    assert run.cells("medrag")[0] == ("medrag-ip-100k", 0.001)


def test_only_the_decision_budget_uses_a_tuned_ef1(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p02-headline")
    ef = {b: lib.parse(common.run_command(run.jobs("laion", "rc-diffusiondb", b, 8)[0][1])).core_ef1 for b in (0.01, 0.1)}
    assert ef[0.01] == 16 and ef[0.1] == common.EF1_DESIGN["rc-diffusiondb"]


def test_dry_mode_and_expected_files(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p02-headline")
    cells, jobs = common.dry_trim(run.cells("laion"), lambda c, b: run.jobs("laion", c, b, 8))
    assert cells == [("rc-diffusiondb", 0.01)] and len(jobs) == 1
    assert "ogreedy.json" in " ".join(run.expected("laion", "rc-diffusiondb", 0.01))
    assert len(run.expected("laion", "rc-diffusiondb", 0.01)) == 8
