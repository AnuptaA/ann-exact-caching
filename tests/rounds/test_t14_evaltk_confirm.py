import json
import sys
from pathlib import Path

import pytest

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


def test_skip_batches_leaves_out_the_first_untried_batches(tmp_path, monkeypatch):
    calls = qv_setup(tmp_path, monkeypatch, stored=["c0"], passing=set())
    qd.confirm_until_floor({("w", "b"): cands(12)}, 3, 1, new_only=True, max_batches=1, skip_batches=2)
    assert calls == ["c7", "c8", "c9"]


def test_first_setting_starts_the_batches_at_that_candidate(tmp_path, monkeypatch):
    calls = qv_setup(tmp_path, monkeypatch, stored=["c0", "c9"], passing=set())
    qd.confirm_until_floor({("w", "b"): cands(12)}, 3, 1, new_only=True, max_batches=2, first_setting="c8")
    assert calls == ["c8", "c10", "c11"]


def test_wait_for_driver_polls_until_the_process_is_gone(monkeypatch):
    import subprocess
    import tk_ext
    codes = iter([0, 0, 1])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, next(codes)))
    monkeypatch.setattr(tk_ext.time, "sleep", lambda s: None)
    tk_ext.wait_for_driver("w:b")
    assert next(codes, None) is None


def charge_store(tmp_path, monkeypatch, runs):
    monkeypatch.setattr(qd, "RES", tmp_path)
    monkeypatch.setattr(qd, "TARGET", 0.89)
    monkeypatch.setattr(qd, "CHARGE_LIMIT", 1.01)
    qd.cell_geometry.cache_clear()
    cell = tmp_path / "w" / "b0.01"
    (cell / "runs").mkdir(parents=True)
    (cell / "cell.json").write_text(json.dumps(dict(dim=8, native_coord_bytes=4, budget_bytes=10000)))
    for tag, (capacity, hit, retention) in runs.items():
        run = dict(args=dict(capacity=capacity, pca_dim=2, regions_charged=1), pca_regions=dict(end=1), hit_rate=hit,
                   retention=retention)
        (cell / "runs" / f"full_{tag}.json").write_text(json.dumps(run))
    return cell


def test_select_follows_the_charge_limit(tmp_path, monkeypatch):
    cell = charge_store(tmp_path, monkeypatch, {"big": (100, 0.09, 0.95), "fits": (96, 0.05, 0.92)})
    qd.select({("w", "0.01"): [("big", None), ("fits", None)]}, "final_x.json")
    final = json.loads((cell / "final_x.json").read_text())
    assert final["setting"] == "fits"
    assert final["meets_target_fresh"] is True


def test_select_without_a_passing_run_takes_the_highest_retention(tmp_path, monkeypatch):
    cell = charge_store(tmp_path, monkeypatch, {"big": (100, 0.09, 0.95), "low": (96, 0.05, 0.50)})
    qd.select({("w", "0.01"): [("big", None), ("low", None)]}, "final_x.json")
    final = json.loads((cell / "final_x.json").read_text())
    assert final["setting"] == "big" and final["meets_target_fresh"] is False


def test_write_infeasible_keeps_existing_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(qd, "RES", tmp_path)
    cell = tmp_path / "w" / "b0.01"
    cell.mkdir(parents=True)
    path = cell / "infeasible_configs.json"
    path.write_text(json.dumps([dict(setting="a", reason="old")]))
    qd.write_infeasible("w", "0.01", [dict(setting="a", reason="new"), dict(setting="b", reason="new")])
    assert json.loads(path.read_text()) == [dict(setting="a", reason="old"), dict(setting="b", reason="new")]
    qd.write_infeasible("w", "0.01", [])
    assert len(json.loads(path.read_text())) == 2


def test_charge_limit_needs_geometry(monkeypatch):
    for name in ("TARGET", "ROUNDS", "NO_PIN", "K", "OUT", "BACKEND"):
        monkeypatch.setattr(at, name, getattr(at, name))
    monkeypatch.setattr(sys, "argv", ["aker_tune.py", "c:0.01", "--confirm-until-floor", "--charge-limit", "1.01"])
    with pytest.raises(SystemExit) as stop:
        at.main()
    assert stop.value.code == 2


def test_tk_ext_aker_options_are_accepted_by_aker_tune():
    import subprocess

    sys.path.insert(0, str(ROOT / "scripts/rounds"))
    import tk_ext

    options = tk_ext.aker_options("c", 0.01, "prox", 0.94, 3, (768, 4, 1000), "backend.npz")
    flags = {token for token in options.split() if token.startswith("--")}
    help_text = subprocess.run([sys.executable, str(ROOT / "simulations/approximate_hits/aker_real/aker_tune.py"), "--help"],
                               capture_output=True, text=True, check=True).stdout
    assert flags and all(flag in help_text for flag in flags)


def stage_fixture(tmp_path, monkeypatch, staged):
    sys.path.insert(0, str(ROOT / "scripts/rounds"))
    import tk_ext

    source = tmp_path / "k10"
    source.mkdir()
    (source / "cell.json").write_text(json.dumps(dict(k=10, top="/ann/k10/top.npy", n_db=5)))
    (source / "top.npy").write_text("top")
    (source / "stream.npy").write_text("stream")
    monkeypatch.setenv("RECAL_BUCKET", "bucket")

    def fake_run(cmd, check):
        Path(cmd[4]).write_text(json.dumps(staged))

    monkeypatch.setattr(tk_ext.subprocess, "run", fake_run)
    return tk_ext, source, tmp_path / "k5"


def test_stage_store_copies_the_source_files(tmp_path, monkeypatch):
    tk_ext, source, store = stage_fixture(tmp_path, monkeypatch, dict(k=5, top="/ann/k5/top.npy", n_db=5))
    tk_ext.stage_store(store, source, "label", "rel", 5)
    assert (store / "top.npy").read_text() == "top" and (store / "stream.npy").read_text() == "stream"
    assert json.loads((store / "cell.json").read_text())["k"] == 5
    assert not (store / "base_pca100k.bin").exists()


def test_stage_store_rejects_a_different_cell(tmp_path, monkeypatch):
    tk_ext, source, store = stage_fixture(tmp_path, monkeypatch, dict(k=5, top="x", n_db=6))
    with pytest.raises(SystemExit):
        tk_ext.stage_store(store, source, "label", "rel", 5)
    assert not (store / "cell.json").exists() and not (store / "top.npy").exists()


def medrag_fixture(tmp_path, monkeypatch, theirs):
    sys.path.insert(0, str(ROOT / "scripts/rounds"))
    import tk_ext

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(tk_ext.common, "REPO", repo)
    monkeypatch.setattr(tk_ext, "MEDRAG_DB_BYTES", 4)
    monkeypatch.setattr(tk_ext, "MEDRAG_MIN_FREE", 0)
    monkeypatch.setenv("RECAL_BUCKET", "bucket")
    store = tmp_path / "store"
    store.mkdir()

    def fake_run(cmd, check=False, cwd=None, env=None):
        if cmd[0] == "aws":
            dest = Path(cmd[4])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(theirs) if dest.name == "cell_medrag_copy.json" else "data")
        else:
            (store / "cell.json").write_text(json.dumps(dict(n_db=5, k=10)))

    monkeypatch.setattr(tk_ext.subprocess, "run", fake_run)
    return tk_ext, store


def test_stage_medrag_accepts_an_identical_cell(tmp_path, monkeypatch):
    tk_ext, store = medrag_fixture(tmp_path, monkeypatch, dict(n_db=5, k=10))
    tk_ext.stage_medrag(store, "medrag-ip-100k", 0.001, 10, "medrag", "rel")
    assert (store / "cell.json").exists()
    assert (tmp_path / "repo/datasets/aker/medrag-ip-docs-f32.npy").is_symlink()


def test_stage_medrag_rejects_a_different_cell(tmp_path, monkeypatch):
    tk_ext, store = medrag_fixture(tmp_path, monkeypatch, dict(n_db=6, k=10))
    with pytest.raises(SystemExit):
        tk_ext.stage_medrag(store, "medrag-ip-100k", 0.001, 10, "medrag", "rel")
    assert not (store / "cell.json").exists()
