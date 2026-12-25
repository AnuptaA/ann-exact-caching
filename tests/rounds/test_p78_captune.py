import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def arms(run, dataset, cell, budget):
    return {name: lib.parse(common.run_command(sets)) for name, sets in run.jobs(dataset, cell, budget, 8)}


def test_grid_and_prefix(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p78-captune")
    assert [len(run.jobs("triviaqa", c, b, 8)) for c, b in run.cells("triviaqa")] == [7] * 4
    assert [len(run.jobs("laion", c, b, 8)) for c, b in run.cells("laion")] == [4, 4]
    got = arms(run, "triviaqa", "triviaqa-ip-0.6", 0.1)
    assert {(a.R, a.max_ball_k) for a in got.values()} == {(100, 50)} | {(r, c) for r in (250, 500) for c in (50, 100, 200)}
    assert all(a.max_queries == 21000 and a.seed == 0 for a in got.values())
    assert all(a.max_ball_k < a.R for a in got.values())


def test_ef1_is_the_cells_tuning(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p78-captune")
    got = arms(run, "triviaqa", "triviaqa-ip-0.99", 0.1)
    assert len({a.core_ef1 for a in got.values()}) == 1


def test_deep_arms_use_r1000_labels(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p83-captune-deep")
    got = arms(run, "triviaqa", "triviaqa-ip-0.6", 0.1)
    assert {(a.R, a.max_ball_k) for a in got.values()} == {(r, c) for r in (750, 1000) for c in (50, 100, 200, 500)}
    assert all(a.backend_file.endswith("triviaqa-ip-0.6-r1000-p21000/diskann.npz") for a in got.values())
    assert all(a.max_ball_k < a.R for a in got.values())


def test_label_build_cells():
    labels = lib.load_jobs("p82-r1000-labels")
    assert labels.R == 1000 and len(labels.cells("triviaqa")) == 2 and labels.cells("laion") == []
