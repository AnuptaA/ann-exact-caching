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


def test_constants_on_three_cells_only(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p10-ablations")
    a = args_of(run, "laion", "rc-diffusiondb", 0.01)
    assert (a["batch_half"].batch, a["batch_double"].batch) == (500, 2000)
    assert (a["window_half"].cal_span, a["window_double"].cal_span) == (10000, 40000)
    assert (a["centers_half"].core_ball_m, a["centers_double"].core_ball_m) == (32, 128)
    assert (a["scoreballs_half"].n_balls, a["scoreballs_double"].n_balls) == (2, 6)
    assert (a["freeball_half"].og_admit_all, a["freeball_double"].og_admit_all) == (10, 40)
    assert len(a) == 19
    total = sum(len(run.jobs(d, c, b, 8)) for d in common.CELLS for c, b in run.cells(d))
    constants = 3 * 10
    assert total == 6 * 9 + constants


def test_seed_one_is_opt_in(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setenv("RECAL_ABL_SEED1", "1")
    run = lib.load_jobs("p10-ablations")
    assert len(run.jobs("medrag", "medrag-ip-100k", 0.001, 8)) == 2 * 19


def test_dry_runs_every_arm_once(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p10-ablations")
    cells, jobs = common.dry_trim(run.cells("spacev"), lambda c, b: run.jobs("spacev", c, b, 8))
    assert cells == [("spacev-aker-0.6", 0.01)] and len(jobs) == 19
