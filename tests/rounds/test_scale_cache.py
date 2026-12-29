"""scale-cache-*: scaling cells with DiskANN labels, their own PQ files and a 40,000-request prefix."""
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)
os.environ["RECAL_SCALE_DISKANN"] = "1"
os.environ["RECAL_SCALE_SIZES"] = "1000000 3000000"

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")
sys.path.insert(0, str(REPO / "scripts" / "rounds"))

import baseline_settings as bs
import common


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def value(sets, key):
    return next(s.split("=", 1)[1] for s in sets if s.startswith(key + "="))


@pytest.fixture(autouse=True)
def scale_env(monkeypatch):
    monkeypatch.setattr(common, "SCALE_DISKANN", True)
    monkeypatch.setenv("RECAL_SCALE_SIZES", "1000000 3000000")


@pytest.fixture
def tuned(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    mod = load("scale-cache-tune")
    name = mod.E01.final_variant("spacev")[0]
    for cell, budget in bs.scale_cells():
        path = tmp_path / common.tuning_file(cell, budget, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"stage1": {"ef": 16}}))
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 64)
    return tmp_path


def test_cells_are_the_chosen_sizes_only():
    cells = load("scale-cache-runs").cells("spacev")
    assert len(cells) == 8 and {bs.scale_split(c)[1] for c, _ in cells} == {1_000_000, 3_000_000}
    assert load("scale-cache-runs").cells("laion") == []


def test_labels_and_pq_follow_the_cell_size():
    assert bs.labels_of("spacev-aker-0.6-n3000000") == "diskann"
    assert common.pq_dir("spacev-aker-0.6-n3000000") == "backends/spacev-n3000000/diskann"
    assert common.pq_dir("spacev-aker-0.6-n10000000") == common.PQ_DIR["spacev"]
    assert common.pq_dir("spacev-aker-0.6") == common.PQ_DIR["spacev"]


def test_runs_use_diskann_labels_prefix_and_three_seeds(tuned):
    mod = load("scale-cache-runs")
    jobs = mod.jobs("spacev", "spacev-aker-0.99-n1000000", 0.1, 4)
    assert [n.rsplit("_", 1)[1] for n, _ in jobs] == ["s0", "s1", "s2"]
    sets = jobs[0][1]
    assert "preset=final-v6" in sets
    assert value(sets, "backend_file").endswith("backends/spacev-aker-0.99-n1000000/diskann.npz")
    assert value(sets, "core_pq_dir").endswith("backends/spacev-n1000000/diskann")
    assert value(sets, "max_queries") == "40000" and value(sets, "core_ef1")


def test_tune_state_job_reads_the_same_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    mod = load("scale-cache-tune")
    (job, sets), = mod.jobs("spacev", "spacev-aker-0.6-n3000000", 0.01, 4)
    assert value(sets, "backend_file").endswith("backends/spacev-aker-0.6-n3000000/diskann.npz")
    assert value(sets, "core_pq_dir").endswith("backends/spacev-n3000000/diskann")
    assert any(s.startswith("save_state=") for s in sets)
    steps = mod.post("spacev", "spacev-aker-0.6-n3000000", 0.01, 4)
    assert len(steps) == 1 and "tune_core.py" in steps[0][1]


def test_aker_tuning_uses_labels_and_the_prefix():
    cmd = bs.aker_tune_cmd("spacev-aker-0.6-n1000000", 0.01)
    assert "AKER_MAX_REQUESTS=40000" in cmd
    assert "--backend-file" in cmd and "spacev-aker-0.6-n1000000/diskann.npz" in cmd
    mod = load("scale-cache-aker")
    assert len(mod.cells("spacev")) == 8


def test_prep_round_covers_the_sizes():
    mod = load("scale-cache-prep")
    steps = mod.post("spacev", "spacev-aker-0.6-n1000000", 0.01, 4)
    assert "scale_prep.py spacev-aker-0.6 1000000" in steps[0][1]


def test_stash_moves_old_tuning_state_and_aker_files(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    import stash_scale_files as st

    cell, budget = next(iter(st.sc.cells("spacev")))
    made = list(st.candidates(cell, budget))
    done = common.RUNS / "scale-cache-tune" / "spacev" / f"state_{cell}_b{budget:g}_native_m16"
    done.mkdir(parents=True)
    (done / "DONE").write_text("rc 0\n")
    for path in made:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("old")
    st.main(tmp_path / "stash")
    assert not any(p.exists() for p in made)
    assert not done.exists()
    assert all((tmp_path / "stash" / p.relative_to(tmp_path)).read_text() == "old" for p in made)


def test_every_scale_cell_has_a_workload():
    from simulations.approximate_hits import workloads

    for cell, _ in bs.scale_cells():
        assert workloads.get(cell).prep == cell
    assert workloads.get("spacev-aker-0.6-n10000000").group == "scale-cache"


def test_full_stream_mode(tuned, monkeypatch):
    monkeypatch.setattr(common, "SCALE_MAXQ", None)
    runs = load("scale-full-runs")
    sets = runs.jobs("spacev", "spacev-aker-0.6-n1000000", 0.01, 4)[0][1]
    assert not any(s.startswith("max_queries=") for s in sets)
    assert "scale-full-runs" in value(sets, "out")
    cell = "spacev-aker-0.6-n1000000"
    assert "AKER_MAX_REQUESTS" not in bs.aker_tune_cmd(cell, 0.01)
    assert "AKER_PREFIX_REQ=40000" in bs.aker_tune_cmd(cell, 0.01)


def test_stash_aker_only_keeps_recal_files(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    import stash_scale_files as st

    cell, budget = next(iter(st.sc.cells("spacev")))
    recal = list(st.candidates(cell, budget))[:2]
    aker = list(st.aker_paths(cell, budget))
    for path in recal + aker:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    st.main(tmp_path / "stash", aker_only=True)
    assert all(p.exists() for p in recal)
    assert not any(p.exists() for p in aker)


def test_stash_all_moves_recal_and_aker_files(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    import stash_scale_files as st

    cell, budget = next(iter(st.sc.cells("spacev")))
    paths = list(st.candidates(cell, budget))[:2] + list(st.aker_paths(cell, budget))
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    st.main(tmp_path / "stash", with_aker_dirs=True)
    assert not any(p.exists() for p in paths)


def test_stash_recal_only_keeps_aker_and_moves_final_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    import stash_scale_files as st

    cell, budget = next(iter(st.sc.cells("spacev")))
    recal = list(st.candidates(cell, budget))[:2]
    aker = list(st.aker_paths(cell, budget))
    for path in recal + aker:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    run = tmp_path / "runs" / "scale-full-runs" / "spacev" / f"{cell}_b{budget:g}_s0"
    run.mkdir(parents=True)
    st.main(tmp_path / "stash", recal_only=True)
    assert not any(p.exists() for p in recal) and not run.exists()
    assert all(p.exists() for p in aker)


def test_retune_uses_request_sample_and_keeps_deep(tmp_path, monkeypatch):
    import argparse
    import numpy as np
    from simulations.approximate_hits import scale_backend as sb

    monkeypatch.setattr(sb, "RES", tmp_path / "res")
    prep = tmp_path / "res" / "online" / "w-n1"
    prep.mkdir(parents=True)
    n_q = 50
    np.save(prep / "q.npy", np.zeros((n_q, 2), dtype=np.float32))
    truth = np.tile(np.arange(500), (n_q, 1))
    np.save(prep / "top500.npy", truth)
    np.savez(prep / "streams.npz", trace=np.arange(200) % n_q)
    out = tmp_path / "res" / "backends" / prep.name
    out.mkdir(parents=True)
    deep = truth[:, :500].astype(np.int32)
    np.savez(out / "diskann.npz", **{"answer_0.95": deep[:, :20], "deep_0.95": deep})
    old = {"targets": {"0.95": {"effort": 64, "recall_deep_at_k": 1.0, "recall_deep_at_R": 1.0}}}
    (out / "diskann.json").write_text(json.dumps(old))
    seen = []

    class Ix:
        def batch_search(self, x, k_neighbors, complexity, beam_width, num_threads):
            seen.append((k_neighbors, complexity))
            ids = np.tile(np.arange(k_neighbors), (len(x), 1))
            if complexity < 160:
                ids[:, 0] = -1
            return ids, None

    args = argparse.Namespace(beam=32, threads=1, target=0.95)
    sb.retune(args, prep, Ix())
    res = json.loads((out / "diskann.json").read_text())
    assert res["targets"]["0.95"]["effort"] == 160
    assert res["tuning"]["previous_list"] == 64
    assert (out / "diskann_pool_tuned.json").exists() and (out / "diskann_pool_tuned.npz").exists()
    assert all(k != 500 for k, _ in seen)
    assert np.array_equal(np.load(out / "diskann.npz")["deep_0.95"], deep)
