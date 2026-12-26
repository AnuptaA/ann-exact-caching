import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from roundlib import REPO  # isort: skip

sys.path.insert(0, str(REPO / "scripts" / "rounds"))

import baseline_settings as bs
import common
import peer

CELLS = [("c-a", 0.01), ("c-a", 0.1), ("c-b", 0.01)]


def test_wanted_cells(monkeypatch):
    monkeypatch.delenv("RECAL_CELLS", raising=False)
    assert common.wanted_cells(CELLS) == CELLS
    monkeypatch.setenv("RECAL_CELLS", "c-a:0.1,c-b:0.01")
    assert common.wanted_cells(CELLS) == [("c-a", 0.1), ("c-b", 0.01)]
    monkeypatch.setenv("RECAL_CELLS", "c-z:0.1")
    with pytest.raises(SystemExit):
        common.wanted_cells(CELLS)


def test_fetch_writes_final_tuned_and_run_stub(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RES", "res")
    monkeypatch.setattr(common, "S3", "s3://b/runs/final")
    monkeypatch.setattr(peer, "LABELS", ["one", "two"])
    final = {"setting": "s1", "meets_target_fresh": True}
    tuned = {"setting": "s1", "args": {"D": 3, "mini": 4}}
    tuned_name = bs.tuned_path("qvcache", "c-a", 0.1).name
    store = {
        f"s3://b/runs/final/p04-qvcache/two/c-a_b0.1_final/final.json": final,
        f"s3://b/runs/final/p04-qvcache/two/c-a_b0.1_tuned/{tuned_name}": tuned,
    }
    monkeypatch.setattr(peer, "read_s3", store.get)
    assert peer.fetch_qv("c-a", 0.1, 0) == 0
    d = tmp_path / bs.qv_cell_dir("c-a", 0.1)
    assert json.loads((d / "final.json").read_text()) == final
    assert json.loads((d / "runs" / "full_s1.json").read_text()) == {"args": tuned["args"]}
    assert json.loads((tmp_path / bs.tuned_path("qvcache", "c-a", 0.1)).read_text()) == tuned


def test_fetch_ignores_mismatched_setting(monkeypatch):
    monkeypatch.setattr(common, "S3", "s3://b/runs/final")
    monkeypatch.setattr(peer, "LABELS", ["one"])
    name = bs.tuned_path("qvcache", "c-a", 0.1).name
    store = {
        "s3://b/runs/final/p04-qvcache/one/c-a_b0.1_final/final.json": {"setting": "s1"},
        f"s3://b/runs/final/p04-qvcache/one/c-a_b0.1_tuned/{name}": {"setting": "s2", "args": {}},
    }
    monkeypatch.setattr(peer, "read_s3", store.get)
    assert peer.find_peer("c-a", 0.1) is None
    assert peer.fetch_qv("c-a", 0.1, 0) == 1


def test_skip_markers_cover_untimed_steps(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RES", "res")
    cell, budget = "triviaqa-ip-0.6", 0.1
    assert peer.skip_markers([(cell, budget)]) == 0
    d = tmp_path / bs.qv_cell_dir(cell, budget)
    for name in ("final.json", "runs/TUNED", "runs/REFINED"):
        assert (d / name).exists()
    assert (tmp_path / bs.tuned_path("qvcache", cell, budget)).exists()
    assert len(list(d.glob("CELL_*"))) == 1
    assert peer.skip_markers([(cell, budget)]) == 1


def test_find_peer_ignores_skip_marker_final(monkeypatch):
    monkeypatch.setattr(common, "S3", "s3://b/runs/final")
    monkeypatch.setattr(peer, "LABELS", ["one", "two"])
    name = bs.tuned_path("qvcache", "c-a", 0.1).name
    store = {
        "s3://b/runs/final/p04-qvcache/one/c-a_b0.1_final/final.json": {},
        f"s3://b/runs/final/p04-qvcache/one/c-a_b0.1_tuned/{name}": {},
        "s3://b/runs/final/p04-qvcache/two/c-a_b0.1_final/final.json": {"setting": "s1"},
        f"s3://b/runs/final/p04-qvcache/two/c-a_b0.1_tuned/{name}": {"setting": "s1", "args": {}},
    }
    monkeypatch.setattr(peer, "read_s3", lambda uri: store.get(uri) or None)
    assert peer.find_peer("c-a", 0.1)[0]["setting"] == "s1"


def test_merge_tuned_settings_keeps_other_cells(tmp_path):
    path = tmp_path / "tuned_settings.json"
    path.write_text(json.dumps({"med|0.001": {"aker": {"a": 1}}, "tq|0.01": {"aker": {"a": 2}}}))
    peer.merge_tuned_settings({"tq|0.01": {"qvcache": {"b": 3}}, "tq|0.1": {"aker": {"a": 4}}}, path)
    data = json.loads(path.read_text())
    assert data["med|0.001"] == {"aker": {"a": 1}}
    assert data["tq|0.01"] == {"aker": {"a": 2}, "qvcache": {"b": 3}}
    assert data["tq|0.1"] == {"aker": {"a": 4}}


def test_input_syncs_skip_large_diskann_index():
    syncs = {src: extra for src, _, extra in peer.input_syncs()}
    assert "ann_pq_*" in syncs["diskann/index_study/aker_tqa/index"]
    assert "diskann/index_study/aker_tqa" not in syncs


def test_cell_step_runs_before_peer_fetch(monkeypatch):
    spec = importlib.util.spec_from_file_location("p06c_jobs", REPO / "scripts" / "rounds" / "p06e-tq-replay" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    names = [s[0] for s in mod.qv_steps("triviaqa-ip-0.6", 0.01)]
    assert names == ["triviaqa-ip-0.6_b0.01_cell", "triviaqa-ip-0.6_b0.01_timed_peerfetch", "triviaqa-ip-0.6_b0.01_timed"]


def test_working_state_skips_marker_without_log(tmp_path):
    (tmp_path / "ogreedy.json").write_text("{}")
    assert common.working_state_report(tmp_path) is None


def test_replay_output_sits_under_this_round(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("p06d_jobs", REPO / "scripts" / "rounds" / "p06e-tq-replay" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.P06B.RUN == "p06e-tq-replay"
    monkeypatch.setattr(common, "RUNS", tmp_path)
    assert mod.P06B.manifest_path("triviaqa") == tmp_path / "p06e-tq-replay" / "triviaqa" / "timed_arms.json"


def test_replay_entry_follows_both_budgets_of_a_cell(monkeypatch):
    spec = importlib.util.spec_from_file_location("p06e_jobs", REPO / "scripts" / "rounds" / "p06e-tq-replay" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(common, "DRY", False)
    cells = mod.cells("triviaqa")
    assert cells == [("triviaqa-ip-0.6", 0.01), ("triviaqa-ip-0.6", 0.1), ("replay|triviaqa-ip-0.6", 0.1),
                     ("triviaqa-ip-0.99", 0.01), ("triviaqa-ip-0.99", 0.1), ("replay|triviaqa-ip-0.99", 0.1)]
    names = [s[0] for s in mod.post("triviaqa", "triviaqa-ip-0.6", 0.1, 8)]
    assert names[-1] == "triviaqa-ip-0.6_b0.1_timed" and not any("replay" in n for n in names)
    monkeypatch.setattr(common, "DRY", True)
    assert mod.cells("triviaqa") == mod.P06B.cells("triviaqa")


def test_fetch_links_the_workload_pca_sample(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RES", "res")
    d = tmp_path / bs.qv_cell_dir("c-a", 0.01)
    pca = d.parent / "base_pca100k.bin"
    pca.parent.mkdir(parents=True)
    pca.write_bytes(b"sample")
    peer.write_peer("c-a", 0.01, {"setting": "s1"}, {"setting": "s1", "args": {}})
    assert (d / "base_pca100k.bin").read_bytes() == b"sample"


def test_fetch_aker_drift_names_and_destination(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "RUNS", tmp_path)
    monkeypatch.setattr(common, "S3", "s3://b/runs/final")
    monkeypatch.setattr(peer, "LABELS", ["one"])
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        dst = Path(cmd[4])
        (dst / "aker.json").write_text("{}")

    monkeypatch.setattr(peer.subprocess, "run", fake_run)
    assert peer.fetch_aker_drift("c-a", 0.01, "shift") == 0
    assert calls[0][3] == "s3://b/runs/final/p03-aker/one/c-a_b0.01_aker_timed_shift/out"
    assert (tmp_path / "p03-aker" / "triviaqa" / "c-a_b0.01_prox_timed_shift" / "out" / "aker.json").exists()


def test_fetch_aker_drift_falls_back_to_untimed_and_own_label(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "RUNS", tmp_path)
    monkeypatch.setattr(common, "S3", "s3://b/runs/final")
    monkeypatch.setattr(peer, "LABELS", ["one"])
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd[3])
        if "/triviaqa/c-a_b0.01_aker_untimed_shift/" in cmd[3] or "/triviaqa/c-a_b0.01_prox_timed_shift/" in cmd[3]:
            (Path(cmd[4]) / "aker.json").write_text("{}")

    monkeypatch.setattr(peer.subprocess, "run", fake_run)
    assert peer.fetch_aker_drift("c-a", 0.01, "shift") == 0
    assert "s3://b/runs/final/p03-aker/triviaqa/c-a_b0.01_prox_timed_shift/out" in calls


def test_fetch_lance_keeps_existing_reads_and_reports_missing_files(monkeypatch, tmp_path):
    monkeypatch.setenv("RECAL_BUCKET", "b")
    monkeypatch.setattr(peer.common, "REPO", tmp_path)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        dst = Path(cmd[4])
        if cmd[2] == "sync":
            for cell in peer.LANCE_CELLS:
                (dst / f"{cell}-lance").mkdir(parents=True, exist_ok=True)
                (dst / f"{cell}-lance" / "lance.npz").write_text("x")
                (dst / f"{cell}-lance" / "lance.json").write_text("{}")
        else:
            dst.write_text("fetched")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(peer.subprocess, "run", fake_run)
    kept = tmp_path / peer.common.RES / "timing_v6" / "triviaqa-ip-0.6-lance" / "depth" / "lance_s3_reads.json"
    kept.parent.mkdir(parents=True)
    kept.write_text("mine")
    assert peer.fetch_lance() == 0
    assert kept.read_text() == "mine"
    assert (kept.parents[2] / "triviaqa-ip-0.99-lance" / "depth" / "lance_s3_reads.json").read_text() == "fetched"
    assert sum(1 for c in calls if c[2] == "cp") == 1


def test_fetch_with_suffix_writes_final_ext_and_stub_only(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RES", "res")
    monkeypatch.setattr(common, "S3", "s3://b/runs/final")
    monkeypatch.setattr(peer, "LABELS", ["one"])
    monkeypatch.setenv("RECAL_PEER_SUFFIX", "_ext")
    monkeypatch.setenv("RECAL_PEER_ROUND", "rr")
    final = {"setting": "s1"}
    store = {
        "s3://b/runs/final/pbcc2-qvcache-retune/one/c-a_b0.1_extconfirm/final_ext.json": final,
        "s3://b/runs/final/rr/one/c-a_b0.1_extexport/ext_args.json": {"setting": "s1", "args": {"D": 3}},
    }
    monkeypatch.setattr(peer, "read_s3", store.get)
    assert peer.fetch_qv("c-a", 0.1, 0) == 0
    d = tmp_path / bs.qv_cell_dir("c-a", 0.1)
    assert json.loads((d / "final_ext.json").read_text()) == final
    assert not (d / "final.json").exists()
    assert json.loads((d / "runs" / "full_s1.json").read_text()) == {"args": {"D": 3}}
    assert not (tmp_path / bs.tuned_path("qvcache", "c-a", 0.1)).exists()


def test_fetch_run_writes_final_and_stub(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RES", "res")
    run = {"args": {"D": 1}, "hit_rate": 0.4, "retention": 0.95}
    monkeypatch.setattr(peer, "read_s3", lambda uri: run if uri == "s3://b/x.json" else None)
    assert peer.fetch_run("c-a", 0.01, "s1", "s3://b/x.json", "_best") == 0
    d = tmp_path / bs.qv_cell_dir("c-a", 0.01)
    final = json.loads((d / "final_best.json").read_text())
    assert final["setting"] == "s1" and final["hit_mean"] == 0.4 and final["meets_target_fresh"]
    assert json.loads((d / "runs" / "full_s1.json").read_text()) == {"args": {"D": 1}}
    assert peer.fetch_run("c-a", 0.01, "s1", "s3://b/missing.json", "_best") == 1
