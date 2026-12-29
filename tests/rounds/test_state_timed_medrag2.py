import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"
CELL = "medrag-ip-100k"


def test_medrag2_steps(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    spec = importlib.util.spec_from_file_location("u141_t", ROUNDS / "u141-recal-state-timed-medrag2" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    steps = mod.post("medrag", CELL, 0.001, 16)
    assert [s[0] for s in steps] == [
        f"{CELL}_base_ref2", f"{CELL}_agree", f"{CELL}_b0.0003_node", f"{CELL}_b0.001_node",
        f"{CELL}_b0.0003_ours", f"{CELL}_b0.001_ours", f"{CELL}_replay_ours"]
    assert f"u133-recal-state-timed-medrag/medrag/{CELL}_base_ref " in steps[1][1] and "enforce" in steps[1][1]
    for step in steps[4:6]:
        assert f"u141-recal-state-timed-medrag2/medrag/{CELL}_base_ref2/backend_deep_lat.npy" in step[1]
