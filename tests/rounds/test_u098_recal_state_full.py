import json

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


@pytest.fixture
def jobs(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    return lib.load_jobs("u098-recal-state-full")


def fake_run(vec_bytes=100):
    aux = dict(cand_ids=100, scoring_set=500, cal_labels=40, credits=10, cand_vectors=9999, total=0)
    log = [dict(n=1000, served=400, aux_bytes=dict(aux, scoring_set=500), charged_bytes=dict(a=1000.0, b=500.0)),
           dict(n=1000, served=300, aux_bytes=dict(aux, scoring_set=800), charged_bytes=dict(a=2000.0, b=500.0))]
    return dict(log=log, args=dict(k=10))


def test_complete_state_is_largest_batch_sum_without_candidate_vectors(jobs):
    st = jobs.complete_state(fake_run(), 100)
    assert st["miss_vectors"] == 700 * 100
    assert st["total"] == 100 + 800 + 40 + 10 + 70000
    assert "cand_vectors" not in st
    assert jobs.charged_bytes(fake_run()) == 2500.0


def test_reduced_budget_subtracts_the_cell_value(jobs):
    assert jobs.reduced_budget("spacev-aker-0.6", 0.003, "spacev") == pytest.approx(0.003 - 2_453_672 * 1.05 / 1e9)
    assert jobs.reduced_budget("medrag-ip-100k", 0.001, "medrag") == pytest.approx(
        0.001 - 1_346 * 1.10 / 23_888_832)


def test_every_cell_has_growth_and_positive_leftover(jobs):
    assert set(jobs.GROWTH) == set(jobs.CELL_STATE)
    for (cell, budget) in jobs.CELL_STATE:
        assert jobs.reduced_budget(cell, budget, jobs.DATASET_OF[cell]) > 0


def test_cells_per_dataset(jobs):
    assert jobs.cells("spacev") == [("spacev-aker-0.6", 0.003), ("spacev-aker-0.6", 0.01), ("spacev-aker-0.6", 0.03),
                                    ("spacev-aker-0.99", 0.003), ("spacev-aker-0.99", 0.01)]
    assert jobs.cells("laion") == [("rc-diffusiondb", 0.003)]
    assert jobs.cells("triviaqa") == [("triviaqa-ip-0.6", 0.003)]
    assert jobs.cells("medrag") == [("medrag-ip-100k", 0.0003), ("medrag-ip-100k", 0.001)]


def test_only_budget_and_out_change(jobs, monkeypatch):
    class Src:
        @staticmethod
        def jobs(dataset, cell, budget, threads):
            return [(f"{cell}_b{budget:g}_s{s}", ["preset=final-v6", f"budget={budget}", "R=128", f"out=/x/{s}", f"seed={s}"])
                    for s in range(3)]

    monkeypatch.setattr(jobs, "source_module", lambda rnd: Src)
    out = jobs.jobs("spacev", "spacev-aker-0.6", 0.003, 8)
    assert len(out) == 3
    for s, (name, sets) in enumerate(out):
        assert name == f"spacev-aker-0.6_b0.003_s{s}"
        assert sets[0] == "preset=final-v6" and sets[2] == "R=128" and sets[4] == f"seed={s}"
        assert sets[1] == "budget=0.000423644"
        assert sets[3].startswith(f"out={common.RUNS}") and "u098-recal-state-full" in sets[3]


def test_mask_budget_out(jobs):
    a = "run --budget 0.003 --seed 0 --out /d/a"
    b = "run --budget 0.0005 --seed 0 --out /e/b"
    assert jobs.mask_budget_out(a) == jobs.mask_budget_out(b)
    assert jobs.mask_budget_out(a) != jobs.mask_budget_out(b.replace("--seed 0", "--seed 1"))


def test_expected_lists_runs_and_report(jobs, monkeypatch):
    monkeypatch.setattr(jobs, "jobs", lambda d, c, b, t: [("a_s0", []), ("a_s1", [])])
    assert jobs.expected("laion", "rc-diffusiondb", 0.003) == ["a_s0/ogreedy.json", "a_s1/ogreedy.json",
                                                              "rc-diffusiondb_b0.003_report/report.json"]
