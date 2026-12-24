import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def arms(run, cell, budget):
    return {name: lib.parse(common.run_command(sets)) for name, sets in run.jobs("triviaqa", cell, budget, 8)}


def test_arms_per_cell(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p75-lockout-seeds")
    assert [len(run.jobs("triviaqa", c, b, 8)) for c, b in run.cells("triviaqa")] == [1, 5, 4]
    assert run.cells("laion") == []


def test_ef1_and_seeds(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p75-lockout-seeds")
    got = arms(run, "triviaqa-ip-0.6", 0.1)
    base = lib.parse(common.run_command(["preset=final"] + common.base_sets(
        "triviaqa-ip-0.6", 0.1, "/x", None, 8, seed=0, variant=run.DEEP.variant("triviaqa"))))
    assert {(a.R, a.core_ef1, a.seed) for a in got.values()} == {
        (500, 64, 0), (500, 64, 1), (500, 64, 2), (250, base.core_ef1, 1), (250, base.core_ef1, 2)}
    assert all(a.max_ball_k == run.DEEP.max_ball_k(a.R) for a in got.values())
    [one] = arms(run, "triviaqa-ip-0.6", 0.01).values()
    assert (one.R, one.core_ef1, one.seed) == (500, 128, 0)
