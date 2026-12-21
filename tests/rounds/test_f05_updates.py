import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

from roundlib import REPO, fake_repo, load_jobs, parse  # isort: skip

import baselines
import common

run = load_jobs("f05-updates")


def names_args(dataset, monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    cell, budget = run.cells(dataset)[0]
    return {n: parse(common.run_command(s)) for n, s in run.jobs(dataset, cell, budget, 8)}


@pytest.mark.parametrize("dataset", ["spacev", "triviaqa"])
def test_update_arms(dataset, monkeypatch, tmp_path):
    args = names_args(dataset, monkeypatch, tmp_path)
    cell = run.cells(dataset)[0][0]
    assert len(args) == 16 and all(a.data_change == "shell" and a.backend_file is None for a in args.values())
    assert args[f"{cell}_upd_gradual_frozen_s0"].freeze_lambda_at == 20000
    assert args[f"{cell}_upd_burst_frozen_s1"].freeze_lambda_at == 40000
    none = args[f"{cell}_upd_burst_none_s0"]
    assert none.debt_budget == 0 and not none.debt_auto and none.reset_on_change == 0
    debt = args[f"{cell}_upd_gradual_debt_s0"]
    assert debt.debt_budget == 60 and debt.debt_auto and debt.delete_rule == "refill" and debt.insert_check == "center-hnsw"
    hold = args[f"{cell}_upd_burst_hold_s0"]
    assert hold.reset_on_change == 0.001 and hold.alarm_mode == "hold" and hold.debt_budget == 0
    assert args[f"{cell}_upd_burst_hold_debt_s0"].debt_budget == 60
    assert f"{cell}_upd_gradual_hold_s0" not in args
    assert {a.seed for a in args.values()} == {0, 1} and all(a.schedule in ("gradual", "burst") for a in args.values())


def test_no_cells_on_other_datasets():
    assert run.cells("laion") == [] and run.cells("medrag") == []


def test_dry_run_reaches_the_burst(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", True)
    args = names_args("spacev", monkeypatch, tmp_path)
    assert {a.max_queries for a in args.values()} == {45000}


def test_baseline_steps_and_expected(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    cell, budget = run.cells("spacev")[0]
    steps = run.post("spacev", cell, budget, 8)
    assert [s[0] for s in steps] == [f"{cell}_upd_{s}_{a}" for s in ("gradual", "burst") for a in ("aker", "aker_d10", "prox")]
    by = {s[0]: s[1] for s in steps}
    assert "--prox-frac 0.05" in by[f"{cell}_upd_burst_prox"] and "--delta 10" in by[f"{cell}_upd_gradual_aker_d10"]
    assert "--data-change shell --schedule burst" in by[f"{cell}_upd_burst_aker"] and "AKER_INIT_FRAC=0.01" in by[f"{cell}_upd_burst_aker"]
    assert "--max-requests" not in by[f"{cell}_upd_burst_aker"]
    monkeypatch.setattr(common, "DRY", True)
    assert "--max-requests 45000" in run.post("spacev", cell, budget, 8)[0][1]
    files = run.expected("spacev", cell, budget)
    assert len(files) == 2 * (16 + 6) and f"{cell}_upd_burst_hold_s1/ogreedy.json" in files and f"{cell}_upd_burst_prox/aker.json" in files


def test_missing_tuned_settings_stop_a_real_run(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch, tuned=False)
    with pytest.raises(SystemExit):
        baselines.tuned("spacev-aker-0.6", 0.01)
    monkeypatch.setattr(common, "DRY", True)
    assert baselines.tuned("spacev-aker-0.6", 0.01)["prox"]["frac"] == 0.05


def test_eval_aker_options_exist():
    text = (REPO / "simulations/approximate_hits/aker_real/eval_aker_real.py").read_text()
    for flag in ("--prep", "--budget", "--delta", "--out", "--prox-frac", "--alpha-tighten", "--alpha-loosen", "--stream", "--warmup",
                 "--data-change", "--schedule", "--max-requests"):
        assert f'"{flag}"' in text


def test_round_files():
    for d in ("spacev", "triviaqa", "laion", "medrag"):
        assert (REPO / "scripts/rounds/f05-updates" / f"{d}.sh").exists()
    assert (REPO / "scripts/rounds/f05-updates/BRANCH").read_text().strip() == "recal"


def test_dry_run_keeps_every_arm_kind(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", True)
    fake_repo(tmp_path, monkeypatch)
    cells, jobs = common.dry_trim(run.cells("triviaqa"), lambda cell, budget: run.jobs("triviaqa", cell, budget, 8))
    assert len(jobs) == 8 and all(n.endswith("_s0") for n, _ in jobs)
    steps = run.post("triviaqa", *cells[0], 8)
    assert len({common.job_kind(cells[0][0], s[0]) for s in steps}) == 6


@pytest.mark.parametrize("dataset", ["spacev", "triviaqa"])
def test_update_arms_use_own_codes(dataset, monkeypatch, tmp_path):
    args = names_args(dataset, monkeypatch, tmp_path)
    assert all(a.core_shell_code == "sq" and a.f == 0.85 for a in args.values())
