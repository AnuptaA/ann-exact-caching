import pytest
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
        text = (ROOT / "scripts/rounds/d07-dry" / f"{d}.sh").read_text()
        assert "/data/runs/dry7" in text and "runs/dry7" in text and "d01-dry" not in text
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


def _common(monkeypatch, dry, runs, **attrs):
    sys.path.insert(0, str(ROOT / "scripts/rounds"))
    import common
    monkeypatch.setattr(common, "DRY", dry)
    monkeypatch.setattr(common, "RUNS", Path(runs))
    for name, value in attrs.items():
        monkeypatch.setattr(common, name, value)
    return common


def test_dry_writes_never_use_real_result_folders(monkeypatch):
    real = _common(monkeypatch, False, "/data/runs/final")
    real_paths = (real.tuning_file("c", 0.01, "v"), real.state_file("c", 0.01, "v"))
    dry = _common(monkeypatch, True, "/data/runs/dry7")
    dry_paths = (dry.tuning_file("c", 0.01, "v"), dry.state_file("c", 0.01, "v"))
    assert not set(real_paths) & set(dry_paths)
    assert "tuning_core_dry7" in dry_paths[0] and "timing_v4_dry7" in dry_paths[1]
    assert not any("_dry" in p for p in real_paths)


@pytest.mark.real_tuning
def test_dry_tuning_input_falls_back_to_real_file(monkeypatch, tmp_path):
    dry = _common(monkeypatch, True, "/data/runs/dry7", REPO=tmp_path, RES="res")
    (tmp_path / "res/tuning_core/c").mkdir(parents=True)
    (tmp_path / "res/tuning_core/c/b0.01.json").write_text("{}")
    assert dry.tuning_input("c", 0.01) == "res/tuning_core/c/b0.01.json"
    (tmp_path / "res/tuning_core_dry7/c").mkdir(parents=True)
    (tmp_path / "res/tuning_core_dry7/c/b0.01.json").write_text("{}")
    assert dry.tuning_input("c", 0.01) == "res/tuning_core_dry7/c/b0.01.json"


def test_pinned_script_checks_out_the_commit_and_restores_the_branch():
    sys.path.insert(0, str(ROOT / "scripts/rounds"))
    import publish
    out = publish.pinned_script("#!/bin/bash\n# round\nexit 0\n", "a" * 40)
    lines = out.splitlines()
    assert lines[0] == "#!/bin/bash"
    assert lines[1] == "PIN=" + "a" * 40
    assert "checkout -q -f --detach" in out and "trap" in out
    assert lines[-2:] == ["# round", "exit 0"]


def test_pinned_script_runs_exec_commands_as_children():
    sys.path.insert(0, str(ROOT / "scripts/rounds"))
    import publish
    out = publish.pinned_script('#!/bin/bash\ncd x\nexec python run.py f01 spacev\n', "b" * 40)
    assert "exec python" not in out and out.splitlines()[-1] == "python run.py f01 spacev"
