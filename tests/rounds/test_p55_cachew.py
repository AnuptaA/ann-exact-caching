import json

import common
from roundlib import fake_repo, load_jobs  # isort: skip

run = load_jobs("p55-cachew")


def test_laion_and_medrag_only(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    assert run.cells("laion") == [("rc-diffusiondb", 0.1)]
    assert run.cells("medrag") == [("medrag-ip-100k", 0.003)]
    assert run.cells("spacev") == []


def test_three_replays_with_workers_and_window(monkeypatch, tmp_path):
    fake_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    cell, budget = run.cells("medrag")[0]
    ours = run.F01.root("medrag") / f"{cell}_b{budget:g}_ours" / "ogreedy.json"
    ours.parent.mkdir(parents=True)
    ours.write_text(json.dumps({"timing": {"hit": [0] * 80000}}))
    steps = run.post("medrag", cell, budget, 4)
    names = [s[0] for s in steps]
    assert names == [f"{cell}_replay_{x}" for x in ("w8_full", "last10k_w0", "last10k_w8")]
    full, w0, w8 = (s[1] for s in steps)
    assert "--cache-workers 8" in full and "--skip" not in full and "--arm none" not in full
    assert "--cache-workers" not in w0 and "--n 10000 --skip 70000" in w0 and "--arm none" in w0
    assert "--cache-workers 8" in w8 and "--n 10000 --skip 70000" in w8
    assert all(s[2].endswith("replay.json") and "p55-cachew" in s[2] for s in steps)
    assert len(run.expected("medrag", cell, budget)) == 6
