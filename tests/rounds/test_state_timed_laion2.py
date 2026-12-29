import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def test_laion2_steps(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    manifest = tmp_path / "timed_arms.json"
    manifest.write_text("{}")
    monkeypatch.setenv("RECAL_BASELINE_ARMS", str(manifest))
    spec = importlib.util.spec_from_file_location("u138_t", ROUNDS / "u138-recal-state-timed-laion2" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    steps = mod.post("laion", "rc-diffusiondb", 0.003, 16)
    assert [s[0] for s in steps] == [
        "rc-diffusiondb_base_ref2", "rc-diffusiondb_agree", "rc-diffusiondb_b0.003_node", "rc-diffusiondb_b0.003_ours"]
    assert "u125-recal-state-timed-laion/laion/rc-diffusiondb_base_ref " in steps[1][1] and "enforce" in steps[1][1]
    assert "u138-recal-state-timed-laion2/laion/rc-diffusiondb_base_ref2/backend_deep_lat.npy" in steps[3][1]
    assert "--budget 0.00277972" in steps[3][1]
