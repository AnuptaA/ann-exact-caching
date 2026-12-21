import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def args_of(run, dataset, cell, budget):
    return {n.split(cell + "_")[1].rsplit("_s", 1)[0]: lib.parse(common.run_command(s)) for n, s in run.jobs(dataset, cell, budget, 8)}


def test_ablation_switches(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p10-ablations")
    a = args_of(run, "triviaqa", "triviaqa-ip-0.6", 0.01)
    assert a["mini"].mini_cache_share == 0.02 and a["noadmit"].og_admit_all == 0 and a["noshell"].f == 1.0
    assert a["nodebt"].debt_budget == 0 and not a["nodebt"].debt_auto
    assert a["k20"].max_ball_k == 20 and a["nocal"].freeze_lambda_at == -1
    assert [(a[f"sq{b}"].core_shell_code, a[f"sq{b}"].bits, a[f"sq{b}"].f) for b in (4, 8, 16)] == [("sq", b, 0.85) for b in (4, 8, 16)]
    assert len(a) == 9 and "batch_half" not in a


def test_ablations_run_one_seed_and_no_constants(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p10-ablations")
    assert len(run.jobs("medrag", "medrag-ip-100k", 0.001, 8)) == 9
    total = sum(len(run.jobs(d, c, b, 8)) for d in common.CELLS for c, b in run.cells(d))
    assert total == 6 * 9


def test_dry_runs_every_arm_once(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p10-ablations")
    cells, jobs = common.dry_trim(run.cells("spacev"), lambda c, b: run.jobs("spacev", c, b, 8))
    assert cells == [("spacev-aker-0.6", 0.01)] and len(jobs) == 9
