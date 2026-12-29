import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


@pytest.fixture
def repo(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    manifest = tmp_path / "timed_arms.json"
    manifest.write_text("{}")
    monkeypatch.setenv("RECAL_BASELINE_ARMS", str(manifest))


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_") + "_t", ROUNDS / name / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_laion_timed_step_differs_from_pa8_only_in_budget(repo):
    new = load("u125-recal-state-timed-laion")
    old = load("pa8-v6-latency")
    cell = "rc-diffusiondb"
    steps = new.post("laion", cell, 0.003, 16)
    ours = [s for s in steps if s[0].endswith("_ours")]
    assert len(ours) == 1
    base_lat = old.old_root("laion") / f"{cell}_base" / old.P01.DEEP_LAT
    ref = old.ours_step("laion", f"{cell}_b0.003_ours", cell, 0.003, base_lat, 16, 0.003)
    got, want = ours[0][1].split(), ref[1].split()
    diff = [(a, b) for a, b in zip(got, want) if a != b]
    assert len(got) == len(want)
    other = [d for d in diff if "u125" not in d[0]]
    assert other == [("0.00277972", "0.003")]


def test_reference_step_reads_old_base_and_is_first(repo):
    new = load("u125-recal-state-timed-laion")
    steps = new.post("laion", "rc-diffusiondb", 0.003, 16)
    assert [s[0] for s in steps] == [
        "rc-diffusiondb_base_ref", "rc-diffusiondb_reference", "rc-diffusiondb_b0.003_ours"]
    assert "p01e-latency" in steps[1][1] and "enforce" in steps[1][1]
    assert "p01e-latency" in steps[0][1]


def test_reference_script_limit(tmp_path):
    spec = importlib.util.spec_from_file_location("ref_t", ROUNDS / "u125-recal-state-timed-laion" / "reference.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    for name, ms in (("old", 29.0), ("near", 29.5), ("far", 30.5)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "backend_s50.json").write_text(json.dumps({"backend": {"mean_ms": ms}}))
    assert ref.main(tmp_path / "old", tmp_path / "near", tmp_path / "o1.json", True) == 0
    assert ref.main(tmp_path / "old", tmp_path / "far", tmp_path / "o2.json", True) == 1
    assert ref.main(tmp_path / "old", tmp_path / "far", tmp_path / "o3.json", False) == 0
