import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def test_tsweep_targets_and_counts(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p07-tsweep")
    total = 0
    for dataset in common.CELLS:
        for cell, budget in run.cells(dataset):
            jobs = run.jobs(dataset, cell, budget, 8)
            total += len(jobs)
            assert sorted({lib.parse(common.run_command(s)).target for _, s in jobs}) == [0.8, 0.85, 0.95]
            assert len(run.expected(dataset, cell, budget)) == 6 * 4
    assert total == 6 * 6


def test_dry_keeps_each_target_once(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p07-tsweep")
    _, jobs = common.dry_trim(run.cells("spacev"), lambda c, b: run.jobs("spacev", c, b, 8))
    assert [n for n, _ in jobs] == [f"spacev-aker-0.6_T{t}_s0" for t in (0.8, 0.85, 0.95)]
