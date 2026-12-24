import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def arms(run, dataset, cell, budget):
    return {name: lib.parse(common.run_command(sets)) for name, sets in run.jobs(dataset, cell, budget, 8)}


def test_arms_per_cell(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p76-cap-tests")
    assert [len(run.jobs("triviaqa", c, b, 8)) for c, b in run.cells("triviaqa")] == [3, 3]
    assert [len(run.jobs("laion", c, b, 8)) for c, b in run.cells("laion")] == [2, 4]
    assert run.cells("spacev") == []


def test_caps_are_distinct_menu_sizes():
    run = lib.load_jobs("p76-cap-tests")
    menu = (10, 20, 50, 100, 200, 500)
    for _, _, r, cap, _, _ in run.ARMS:
        assert cap in menu and cap < r


def test_ef1_and_caps(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p76-cap-tests")
    got = arms(run, "triviaqa", "triviaqa-ip-0.6", 0.1)
    base = lib.parse(common.run_command(["preset=final"] + common.base_sets(
        "triviaqa-ip-0.6", 0.1, "/x", None, 8, seed=0, variant=run.DEEP.variant("triviaqa"))))
    assert {(a.R, a.max_ball_k, a.core_ef1, a.seed) for a in got.values()} == {
        (500, 200, 64, 0), (250, 100, base.core_ef1, 0), (250, 50, base.core_ef1, 0)}


def test_laion_uses_r250_labels(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p76-cap-tests")
    got = arms(run, "laion", "rc-diffusiondb", 0.1)
    assert {(a.R, a.max_ball_k, a.seed) for a in got.values()} == {(250, 100, 0), (250, 50, 0), (250, 200, 1), (250, 200, 2)}
    assert all(a.backend_file.endswith("rc-diffusiondb-r250/diskann.npz") for a in got.values())
