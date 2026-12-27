import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simulations/approximate_hits"))
sys.path.insert(0, str(ROOT / "simulations/approximate_hits/aker_real"))
import aker_tune as at  # noqa: E402
import qv_det_final as qd  # noqa: E402


def qv_setup(tmp_path, monkeypatch, stored, passing):
    runs = tmp_path / "runs"
    runs.mkdir()
    for tag in stored:
        (runs / f"full_{tag}.json").write_text('{"retention": 0.5}')
    calls = []

    def confirm(step, workers):
        for k, cs in step.items():
            for tag, _ in cs:
                calls.append(tag)
                (runs / f"full_{tag}.json").write_text('{"retention": 0.5}')

    monkeypatch.setattr(qd, "runs_dir", lambda w, b: runs)
    monkeypatch.setattr(qd, "confirm", confirm)
    monkeypatch.setattr(qd, "meets_floor", lambda w, b, tag: tag in passing and (runs / f"full_{tag}.json").exists())
    return calls


def cands(n):
    return [(f"c{i}", []) for i in range(n)]


def test_new_only_skips_stored_runs_and_ignores_stored_pass(tmp_path, monkeypatch):
    calls = qv_setup(tmp_path, monkeypatch, stored=["c0", "c1"], passing={"c1"})
    qd.confirm_until_floor({("w", "b"): cands(8)}, 3, 1, new_only=True)
    assert calls == ["c2", "c3", "c4", "c5", "c6", "c7"]


def test_new_only_stops_after_the_first_new_batch_with_a_pass(tmp_path, monkeypatch):
    calls = qv_setup(tmp_path, monkeypatch, stored=["c0", "c1"], passing={"c1", "c5"})
    qd.confirm_until_floor({("w", "b"): cands(9)}, 3, 1, new_only=True)
    assert calls == ["c2", "c3", "c4", "c5", "c6", "c7"]
    assert "c8" not in calls


def test_new_only_off_stops_on_stored_pass(tmp_path, monkeypatch):
    calls = qv_setup(tmp_path, monkeypatch, stored=["c0", "c1"], passing={"c1"})
    qd.confirm_until_floor({("w", "b"): cands(6)}, 3, 1)
    assert calls == []


def test_new_only_all_stored_runs_nothing(tmp_path, monkeypatch):
    calls = qv_setup(tmp_path, monkeypatch, stored=["c0", "c1"], passing=set())
    plan = {("w", "b"): cands(2)}
    qd.confirm_until_floor(plan, 3, 1, new_only=True)
    assert calls == []
    assert plan[("w", "b")] == []


def test_ranked_aker_mode_prox(tmp_path, monkeypatch):
    monkeypatch.setattr(at, "OUT", tmp_path)
    monkeypatch.setattr(at, "TARGET", 0.89)
    monkeypatch.setattr(at, "DIRSUF", "")
    pre = tmp_path / "cell" / "trace_b0.01_pre"
    pre.mkdir(parents=True)
    for name, hit, ret in [("prox_0.2", 0.02, 0.90), ("prox_0.1", 0.03, 0.91), ("prox_0.3", 0.04, 0.80),
                           ("init_at0.9_0.1", 0.05, 0.95)]:
        (pre / f"{name}.json").write_text(json.dumps({"summary": {"hit_rate": hit, "retention_vs_backend": ret}}))
    assert at.ranked_aker("cell", "0.01", "prox") == [("prox", 0.1), ("prox", 0.2)]
    assert at.ranked_aker("cell", "0.01") == [("init_at0.9", 0.1)]


def test_args_only_file_is_not_a_run(tmp_path, monkeypatch):
    calls = qv_setup(tmp_path, monkeypatch, stored=["c0"], passing=set())
    (tmp_path / "runs" / "full_c1.json").write_text(json.dumps({"args": {}}))
    qd.confirm_until_floor({("w", "b"): cands(3)}, 3, 1, new_only=True)
    assert calls == ["c1", "c2"]


def test_max_batches_caps_new_batches(tmp_path, monkeypatch):
    calls = qv_setup(tmp_path, monkeypatch, stored=["c0"], passing=set())
    stopped = qd.confirm_until_floor({("w", "b"): cands(12)}, 3, 1, new_only=True, max_batches=2)
    assert stopped
    assert calls == ["c1", "c2", "c3", "c4", "c5", "c6"]
