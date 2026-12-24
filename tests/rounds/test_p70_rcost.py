import common
from roundlib import fake_repo, load_jobs  # isort: skip

run = load_jobs("p70-rcost")


def test_triviaqa_and_laion_only(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    assert [c for c, _ in run.cells("triviaqa")] == ["triviaqa-ip-0.6", "triviaqa-ip-0.99"]
    assert [c for c, _ in run.cells("laion")] == ["rc-diffusiondb"]
    assert run.cells("spacev") == [] and run.cells("medrag") == []


def test_one_step_per_cell_with_the_r_list(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    cell, budget = run.cells("triviaqa")[0]
    (name, cmd, out, keep), = run.post("triviaqa", cell, budget, 4)
    assert name == f"{cell}_rcost" and out.endswith("rcost.json") and "p70-rcost" in out
    assert "--r-list 100 128 250 500" in cmd and f"{cell}_nodes_check" in cmd
    cell, budget = run.cells("laion")[0]
    assert "--r-list 100 128 250" in run.post("laion", cell, budget, 4)[0][1]
    assert len(run.expected("triviaqa", cell, budget)) == 3
