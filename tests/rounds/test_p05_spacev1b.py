"""p05-spacev1b: fetch script syntax, check_prefix on synthetic pieces, and the markers p16 relies on."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np

ROUND = Path(__file__).resolve().parents[2] / "scripts" / "rounds" / "p05-spacev1b"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROUND / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_fetch_script_parses():
    assert subprocess.run(["bash", "-n", str(ROUND / "fetch_pieces.sh")]).returncode == 0


def test_markers_match_p16():
    jobs = load("jobs")
    steps = {name: marker for name, _, marker, _ in jobs.post("spacev", "spacev1b", 0.0, 4)}
    assert steps["fetch_pieces"] == "datasets/aker/spacev1b/base/vectors_3.bin"
    assert steps["base_100m"] == "datasets/aker/spacev1b/spacev-100m-f32.npy"


def test_check_prefix(tmp_path, monkeypatch):
    check = load("check_prefix")
    n, d = 40, 4
    monkeypatch.setattr(check, "N", n)
    monkeypatch.setattr(check, "D", d)
    monkeypatch.setattr(check, "BLOCK", 16)
    monkeypatch.setattr(check, "BASE_10M", tmp_path / "ten.npy")
    monkeypatch.setattr(check, "MARKER", tmp_path / "ok")
    x = np.random.default_rng(0).integers(-100, 100, (n, d), dtype=np.int8)
    np.save(tmp_path / "ten.npy", x.astype(np.float32))
    with open(tmp_path / "vectors_1.bin", "wb") as f:
        f.write(np.array([n, d], np.int32).tobytes() + x.tobytes())
    check.main(tmp_path)
    assert (tmp_path / "ok").exists()
    (tmp_path / "ok").unlink()
    np.save(tmp_path / "ten.npy", (x + 1).astype(np.float32))
    try:
        check.main(tmp_path)
    except SystemExit:
        pass
    assert not (tmp_path / "ok").exists()
