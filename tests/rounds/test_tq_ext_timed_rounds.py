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


def test_replay_best_has_only_ours_and_the_new_qvcache_arm(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setenv("RECAL_REAL_RUNS", str(tmp_path))
    jobs = lib.load_jobs("t05-tq-replay-best")
    monkeypatch.setattr(common, "REPO", tmp_path)
    cell, budget = jobs.CELL
    try:
        jobs.arms("triviaqa", cell, budget)
        raise AssertionError("a missing recording must stop the round")
    except SystemExit:
        pass
    timed = jobs.timed_path(cell, budget)
    timed.parent.mkdir(parents=True)
    timed.write_text("{}")
    arms = jobs.arms("triviaqa", cell, budget)
    assert [a.split("=")[0] for a in arms] == ["ours@0.01", "qvcache@0.01"]
    assert arms[1].endswith(f"timed_{jobs.SETTING}.json")
    name, cmd, marker, keep = jobs.post("triviaqa", cell, budget, 1)[0]
    assert "none" not in cmd and cmd.count("--arm") == 2 and "p01e-latency" in cmd
    assert "p9zi-latency-v6-tq/triviaqa/triviaqa-ip-0.99_b0.01_ours/ogreedy.json" in arms[0]


def test_laion_ext_continue_has_deadline_and_requires_a_pass_for_timing(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    jobs = lib.load_jobs("t06-laion-ext-continue")
    assert jobs.cells("laion") == [jobs.CELL] and jobs.cells("spacev") == []
    steps = jobs.post("laion", *jobs.CELL, 1)
    confirm, timed = steps[0][1], steps[1][1]
    assert "--until-floor" in confirm and "--stop-at 2026-12-27T13:00:00Z" in confirm and "--out-suffix _ext2" in confirm
    assert "--max-confirm 1000" in confirm and "--batch-minutes 55" in confirm
    assert "--require-meets" in timed and "--out-suffix '_ext2'" in timed
    assert steps[0][3] and any("ext_tried_ext2.json" in k for k in steps[0][3])


def test_laion_r100_round_is_the_pbc5_job_under_a_later_name(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    old = lib.load_jobs("pbc5-v13-laion3pct-r100c50")
    new = lib.load_jobs("t07-v13-laion3pct-r100c50")
    assert new.RUN == "t07-v13-laion3pct-r100c50" and new.R == old.R and new.CAP == old.CAP and new.SOURCE == old.SOURCE


def test_spacev_replay_best_is_anchored_per_cell(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setenv("RECAL_REAL_RUNS", str(tmp_path))
    monkeypatch.setattr(common, "REPO", tmp_path)
    jobs = lib.load_jobs("t08-spacev-qv-replay-best")
    monkeypatch.setattr(jobs.common, "deep_for", lambda cell, *a, **k: [128])
    assert [c for c, _ in jobs.cells("spacev")] == list(jobs.BUDGETS) and jobs.cells("laion") == []
    cell, budget = jobs.cells("spacev")[0]
    try:
        jobs.arms("spacev", cell)
        raise AssertionError("a missing recording must stop the round")
    except SystemExit:
        pass
    for b in jobs.BUDGETS[cell]:
        cell_dir = tmp_path / jobs.bs.qv_cell_dir(cell, b)
        (cell_dir / "runs").mkdir(parents=True)
        (cell_dir / "final.json").write_text('{"setting": "S1"}')
        (cell_dir / "runs" / "timed_S1.json").write_text("{}")
    arms = jobs.arms("spacev", cell)
    assert [a.split("=")[0] for a in arms] == ["ours@0.01", "ours@0.1", "qvcache@0.01", "qvcache@0.1"]
    assert arms[2].endswith("timed_S1.json")
    name, cmd, marker, keep = jobs.post("spacev", cell, budget, 1)[0]
    assert "none" not in cmd and cmd.count("--arm") == 4
    assert f"{jobs.V13_ROUND[cell]}/spacev/{cell}_b0.1_ours/ogreedy.json" in arms[1]
    assert "--k-deep 128" in cmd
    expected = jobs.timed_path(cell, budget)
    monkeypatch.setattr(common, "DRY", True)
    assert jobs.timed_path(cell, budget) == expected


def test_medrag_ext_continue_has_no_deadline_and_no_cap(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    jobs = lib.load_jobs("t09-medrag-ext-continue")
    assert jobs.cells("medrag") == [jobs.CELL] and jobs.cells("laion") == []
    steps = jobs.post("medrag", *jobs.CELL, 1)
    confirm, timed = steps[0][1], steps[1][1]
    assert "--until-floor" in confirm and "--max-confirm 1000" in confirm and "--out-suffix _ext2" in confirm
    assert "--stop-at" not in confirm and "--require-meets" in timed


def test_spacev_drift_qv_round_matches_the_p99zzs2_replay_options(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setenv("RECAL_AKER_TAG", "_pbcc2")
    jobs = lib.load_jobs("t10-spacev-drift-qv-new")
    monkeypatch.setattr(jobs.common, "deep_for", lambda cell, *a, **k: [128])
    assert jobs.cells("spacev") == [jobs.CELL] and jobs.cells("laion") == []
    qv, replay = jobs.post("spacev", *jobs.CELL, 1)
    assert "--stream multishift" in qv[1] and "--qv-res qvcache_det_diskann_pbcc2" in qv[1] and "--budget 0.01" in qv[1]
    cmd = replay[1]
    assert "--k-deep 128" in cmd and "--stream-name multishift" in cmd and "--clients 16" in cmd and "--n 1000000" in cmd
    assert cmd.count("--arm") == 2 and "--arm ours_debt=" in cmd and "p99zzs2-v6-spacev-drift-replay" in cmd
    assert cmd.index("--arm ours_debt=") < cmd.index("--arm qvcache=")
    monkeypatch.setattr(common, "DRY", True)
    qv, replay = jobs.post("spacev", *jobs.CELL, 1)
    assert "--qv-res qvcache_det_diskann_pbcc2" in qv[1] and "--max-queries" in qv[1]


def test_fullfiles_listing_is_numbers_only(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("t11_collect", "scripts/rounds/t11-medrag-qv003-fullfiles/collect.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runs = tmp_path / "res" / "w" / "b0.1" / "runs"
    runs.mkdir(parents=True)
    (runs / "first_full_A.json").write_text(json.dumps(dict(hit_rate=0.1, retention=0.8, text="secret",
                                                            args=dict(capacity=5, regions_charged=7, pca_dim=16, buckets=8),
                                                            pca_regions={"end": 9})))
    (runs / "full_B.json").write_text("{bad")
    (runs / "A_q40000.json").write_text("{}")
    (tmp_path / "res" / "w" / "b0.1" / "cell.json").write_text(json.dumps(dict(budget_bytes=10, dim=4, native_coord_bytes=4)))
    monkeypatch.setattr(mod.common, "RES", str(tmp_path / "res"))
    monkeypatch.setattr(sys, "argv", ["x", "--res", ".", "--cell", "w", "--budget", "0.1", "--out", str(tmp_path / "o.json")])
    mod.main()
    out = json.loads((tmp_path / "o.json").read_text())
    assert [f["name"] for f in out["files"]] == ["first_full_A.json", "full_B.json"]
    first = out["files"][0]
    assert first["regions_charged"] == 7 and first["regions_end"] == 9 and "text" not in first and out["files"][1]["error"]
