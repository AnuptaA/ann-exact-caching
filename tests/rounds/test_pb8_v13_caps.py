import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def arms(run, dataset, cell, budget):
    return {name: lib.parse(common.run_command(sets)) for name, sets in run.jobs(dataset, cell, budget, 8)}


def test_v13_captests_arms_per_cell(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("pb8-v13-captests")
    assert [len(run.jobs("triviaqa", c, b, 8)) for c, b in run.cells("triviaqa")] == [5, 5]
    assert [len(run.jobs("laion", c, b, 8)) for c, b in run.cells("laion")] == [4, 6]
    assert run.cells("spacev") == [] and run.cells("medrag") == []


def test_v13_captests_includes_the_comparison_runs_and_no_cap_equals_r(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("pb8-v13-captests")
    assert all(cap < r for _, _, r, cap, _, _ in run.ARMS)
    got = arms(run, "laion", "rc-diffusiondb", 0.1)
    assert {(a.R, a.max_ball_k) for a in got.values() if a.seed == 0} >= {(250, 200), (250, 100), (250, 50)}
    assert any(a.R == 100 for a in got.values())


def test_v13_captune_is_the_40k_grid():
    old = lib.load_jobs("p84-captune-40k")
    new = lib.load_jobs("pb9-v13-captune-40k")
    assert new.RUN == "pb9-v13-captune-40k" and new.PREFIX == 40000
    assert new.GRID == old.GRID and new.CELLS == old.CELLS
    assert all(cap < r for r, cap in new.GRID if r != 100)


def test_v13_rounds_sort_after_published_ones():
    assert "pb8-v13-captests" > "pb7-v13-lance" and "pb9-v13-captune-40k" > "pb8-v13-captests"
    assert "pb7z-dry-v13-caps" > "pb7-v13-lance" and "pb7z-dry-v13-caps" < "pb8-v13-captests"
