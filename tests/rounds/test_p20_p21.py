import subprocess
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROOT = Path(__file__).resolve().parents[2]


def args_of(run, dataset, cell, budget):
    return {n.split(cell + "_")[1].rsplit("_s", 1)[0]: lib.parse(common.run_command(s)) for n, s in run.jobs(dataset, cell, budget, 8)}


def test_sensitivity_all_cells_ten_runs_each(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.delenv("RECAL_SENS_SCOPE", raising=False)
    run = lib.load_jobs("p20-sensitivity")
    a = args_of(run, "laion", "rc-diffusiondb", 0.01)
    assert (a["batch_half"].batch, a["batch_double"].batch) == (500, 2000)
    assert (a["window_half"].cal_span, a["window_double"].cal_span) == (10000, 40000)
    assert (a["centers_half"].core_ball_m, a["centers_double"].core_ball_m) == (32, 128)
    assert (a["scoreballs_half"].n_balls, a["scoreballs_double"].n_balls) == (2, 6)
    assert (a["freeball_half"].og_admit_all, a["freeball_double"].og_admit_all) == (10, 40)
    assert len(a) == 10
    counts = {d: sum(len(run.jobs(d, c, b, 8)) for c, b in run.cells(d)) for d in common.CELLS}
    assert counts == {"spacev": 20, "triviaqa": 20, "laion": 10, "medrag": 10}


def test_sensitivity_two_workloads_fallback(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setenv("RECAL_SENS_SCOPE", "two")
    run = lib.load_jobs("p20-sensitivity")
    assert run.cells("spacev") == [("spacev-aker-0.6", 0.01)] and run.cells("laion") == [("rc-diffusiondb", 0.01)]
    assert run.cells("triviaqa") == [] and run.cells("medrag") == []
    monkeypatch.setenv("RECAL_SENS_SCOPE", "some")
    with pytest.raises(SystemExit):
        run.cells("spacev")


def test_drift_extra_scopes_and_streams(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.delenv("RECAL_DRIFT_EXTRA_SCOPE", raising=False)
    run = lib.load_jobs("p21-drift-extra")
    assert all(run.cells(d) for d in common.CELLS)
    assert run.extra_stream("spacev") == "shift" and run.extra_stream("laion") == "multishift"
    steps = run.post("laion", "rc-diffusiondb", 0.01, 8)
    assert [s[0] for s in steps][0] == "rc-diffusiondb_prep" and len(steps) == 7
    assert all("stream=multishift" in s[1] or "stream" in s[1] for s in steps[1:4])
    assert "--add-multishift" in steps[0][1]
    names = [s[0] for s in steps[4:]]
    assert names == ["rc-diffusiondb_unservable_prep", "rc-diffusiondb_unservable_ours_s0", "rc-diffusiondb_unservable_report"]
    ours = lib.parse(steps[5][1])
    final = lib.parse(steps[2][1])
    assert ours.stream == "unservable" and ours.debt_budget == final.debt_budget > 0 and ours.alarm_mode == final.alarm_mode
    assert "unservable_stream.py" in steps[4][1] and "--base shift" in steps[4][1] and "--check" in steps[4][1]
    assert "unservable_report.py" in steps[6][1]
    spacev = run.post("spacev", "spacev-aker-0.6", 0.01, 8)
    assert "--base multishift" in spacev[4][1]
    assert any(f.endswith("report.json") for f in run.expected("laion", "rc-diffusiondb", 0.01))
    monkeypatch.setenv("RECAL_DRIFT_EXTRA_SCOPE", "one")
    assert run.cells("spacev") and not run.cells("triviaqa") and not run.cells("laion") and not run.cells("medrag")


def test_new_rounds_have_branch_and_scripts():
    for rnd in ("p20-sensitivity", "p21-drift-extra"):
        d = ROOT / "scripts" / "rounds" / rnd
        assert (d / "BRANCH").read_text().strip() == "recal"
        for ds in ("spacev", "triviaqa", "laion", "medrag"):
            assert subprocess.run(["bash", "-n", str(d / f"{ds}.sh")]).returncode == 0
            assert f"run.py {rnd} {ds}" in (d / f"{ds}.sh").read_text()
