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
    assert a["noshell"].f == 1.0 and a["ballk"].max_ball_k == 10 and a["bestball"].core_serve_balls == 1
    assert a["nodebt"].debt_budget == 0 and not a["nodebt"].debt_auto and a["nocal"].freeze_lambda_at == -1
    assert (a["sq4"].core_shell_code, a["sq4"].bits, a["sq4"].f) == ("sq", 4, 0.85)
    assert a["nocalib"].uncalibrated and a["oracle"].oracle_serve
    assert a["exact"].backend_file is None and all(a[k].backend_file for k in ("noshell", "ballk", "sq4"))
    assert len(a) == 9 and not {"mini", "noadmit", "k20", "sq8", "sq16"} & set(a)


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


def test_p10c_runs_only_the_oracle_arm_under_its_own_name():
    from roundlib import load_jobs
    run = load_jobs("p10c-oracle")
    assert set(run.arms("spacev-aker-0.6")) == {"oracle"} and run.P10.RUN == "p10c-oracle"
    assert all(f.startswith("spacev-aker-0.6_oracle_s0/") for f in run.expected("spacev", "spacev-aker-0.6", 0.01))


def test_p10d_oracle_runs_without_the_damage_budget():
    from roundlib import load_jobs
    run = load_jobs("p10d-oracle")
    assert run.arms("spacev-aker-0.6")["oracle"] == ["oracle_serve=True", "debt_budget=0", "debt_auto=False"]
    assert run.P10.RUN == "p10d-oracle"


def test_p10b_runs_only_missing_arms_on_spacev_and_medrag():
    from roundlib import load_jobs
    rerun = load_jobs("p10b-ablations")
    assert set(rerun.arms("spacev-aker-0.6")) == {"ballk", "bestball", "nocalib", "oracle", "exact"}
    assert set(rerun.arms("medrag-ip-100k")) == {"ballk", "bestball", "nocalib", "oracle", "exact"}
    assert len(rerun.arms("rc-diffusiondb")) == 9 and "sq4" in rerun.arms("rc-diffusiondb")
    assert rerun.P10.RUN == "p10b-ablations"
