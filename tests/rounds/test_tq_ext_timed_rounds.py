import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def test_export_writes_setting_and_args(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[2] / "scripts" / "rounds"
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "pbcd3-tq-ext-export"))
    import baseline_settings as bs
    import export

    monkeypatch.setattr(sys, "path", sys.path)
    monkeypatch.setattr(bs.common, "REPO", tmp_path)
    d = Path(bs.qv_cell_dir("c-a", 0.1))
    monkeypatch.chdir(tmp_path)
    (d / "runs").mkdir(parents=True)
    (d / "final_ext.json").write_text(json.dumps({"setting": "s1"}))
    (d / "runs" / "full_s1.json").write_text(json.dumps({"args": {"D": 3}, "x": 1}))
    out = tmp_path / "o" / "ext_args.json"
    monkeypatch.setattr(sys, "argv", ["export", "--cell", "c-a", "--budget", "0.1", "--out", str(out)])
    assert export.main() == 0
    assert json.loads(out.read_text()) == {"setting": "s1", "args": {"D": 3}}


def test_timed_round_fetches_then_times_the_ext_setting(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    jobs = lib.load_jobs("s1-tq-qv-ext-timed")
    steps = jobs.post("triviaqa", *jobs.CELL, 1)
    names = [s[0] for s in steps]
    assert names[-2:] == ["triviaqa-ip-0.99_b0.003_peerfetch", "triviaqa-ip-0.99_b0.003_timed"]
    assert "RECAL_PEER_SUFFIX=_ext" in steps[-2][1] and "--out-suffix _ext" in steps[-1][1] and "--timed" in steps[-1][1]
    monkeypatch.setattr(common, "DRY", True)
    assert not any(s[0].endswith("_timed") for s in jobs.post("triviaqa", *jobs.CELL, 1))


def test_best_timed_round_fetches_the_run_then_times_it(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "S3", "s3://b/runs/final")
    jobs = lib.load_jobs("t04-tq-qv-best-timed")
    steps = jobs.post("triviaqa", *jobs.CELL, 1)
    assert [s[0] for s in steps[-2:]] == ["triviaqa-ip-0.99_b0.01_runfetch", "triviaqa-ip-0.99_b0.01_timed"]
    assert "s3://b/runs/final/qvcache-results/laion/triviaqa-ip-0.99/b0.01/runs/full_D0.0025_m2_p0.9_r32x16_SEQUENTIAL_ALL.json" in steps[-2][1]
    assert "--out-suffix _best" in steps[-1][1] and "--timed" in steps[-1][1]
    monkeypatch.setattr(common, "DRY", True)
    assert not any(s[0].endswith("_timed") for s in jobs.post("triviaqa", *jobs.CELL, 1))
