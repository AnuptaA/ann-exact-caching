import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib


def test_labels_step_builds_r128_file(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p93-spacev-r128-labels")
    assert run.cells("spacev") == [("spacev-aker-0.6", 0.01)]
    assert run.cells("laion") == [] and run.cells("triviaqa") == []
    [(name, cmd, marker, keep)] = run.post("spacev", "spacev-aker-0.6", 0.01, 8)
    assert name == "spacev-aker-0.6_labels"
    assert "--R 128 --narrower" in cmd and "deep_labels.py" in cmd and "--limit" not in cmd
    assert marker.endswith("backends/spacev-aker-0.6-r128/diskann.npz")
    assert keep == [marker.replace("npz", "json")]
