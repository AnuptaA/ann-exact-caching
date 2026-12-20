import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simulations.approximate_hits.online_sim import unique_rows  # noqa: E402


def test_unique_rows_keeps_each_id_once():
    rows = np.array([[3, 1, 1, 1], [5, 4, 3, 2], [7, 7, 2, 7]])
    out = unique_rows(rows, 99)
    assert out.tolist() == [[3, 1, 99, 99], [5, 4, 3, 2], [7, 99, 2, 99]]


def test_d02_scripts_use_their_own_folders():
    for d in ("spacev", "triviaqa", "laion", "medrag"):
        text = (ROOT / "scripts/rounds/d06-dry" / f"{d}.sh").read_text()
        assert "/data/runs/dry6" in text and "runs/dry6" in text and "d01-dry" not in text
        assert not re.search(r"/data/runs/dry\b", text)


def test_run_post_skipped_still_writes_done(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts/rounds"))
    import common
    marker = tmp_path / "marker"
    marker.write_text("x")
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(common, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(common, "sync", lambda *a, **k: None)
    monkeypatch.setattr(common, "commit", lambda: "x")
    monkeypatch.setattr(common, "installed_versions", lambda: {})
    (tmp_path / "keep.json").write_text("{}")
    name, status = common.run_post("r", "d", "step", "false", "marker", ["keep.json"])
    out = tmp_path / "runs/r/d/step"
    assert status == "skipped" and (out / "DONE").exists() and (out / "keep.json").exists()
    assert json.loads((out / "job.json").read_text())["skipped"] is True


def test_first_occurrences_keeps_order():
    from simulations.approximate_hits.online_sim import first_occurrences
    assert first_occurrences(np.array([5, 3, 5, 9, 3])).tolist() == [5, 3, 9]
    ids = np.array([1, 2, 3])
    assert first_occurrences(ids) is ids
