import importlib.util
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("RECAL_BUCKET", "test")
SPEC = importlib.util.spec_from_file_location("streamcheck", Path(__file__).parents[2] / "scripts/rounds/u257-streamcheck/streamcheck.py")
sc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sc)


def test_compare_file_reports_first_differing_array(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, random=np.arange(5), shift=np.arange(5))
    np.savez(b, random=np.arange(5), shift=np.array([0, 1, 2, 4, 3]))
    res = sc.compare_file(a, b)
    assert res["match"] is False
    assert res["first_differing_array"] == "shift"
    assert res["arrays"]["shift"]["differing_elements"] == 2
    assert res["arrays"]["random"]["match"] is True


def test_compare_file_same_arrays_match_even_if_bytes_differ(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, x=np.arange(3))
    np.savez_compressed(b, x=np.arange(3))
    res = sc.compare_file(a, b)
    assert res["match"] is True
    assert res["file_sha_match"] is False


def test_compare_file_stored_missing(tmp_path):
    b = tmp_path / "b.npy"
    np.save(b, np.arange(3))
    res = sc.compare_file(tmp_path / "a.npy", b)
    assert res["match"] is None
    assert res["note"] == "stored missing"


def test_scaling_prep_compared_with_parent(tmp_path, monkeypatch):
    online = tmp_path / "online"
    for name in ("w", "w-n1000"):
        (online / name).mkdir(parents=True)
        np.save(online / name / "q.npy", np.arange(4))
    np.save(online / "w-n1000" / "clusters.npy", np.arange(2))
    monkeypatch.setattr(sc, "ONLINE", online)
    rows = sc.check_scaling("w")
    assert rows[0]["prep"] == "w-n1000"
    assert rows[0]["q.npy"]["match"] is True
    assert rows[0]["clusters.npy"]["match"] is None
