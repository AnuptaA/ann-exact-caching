import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def test_labels_step_builds_r250_file(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p73-r250-labels")
    assert run.cells("laion") == [("rc-diffusiondb", 0.01)]
    assert run.cells("triviaqa") == []
    [(name, cmd, marker, keep)] = run.post("laion", "rc-diffusiondb", 0.01, 8)
    assert name == "rc-diffusiondb_labels"
    assert "--R 250" in cmd and "deep_labels.py" in cmd and "--limit" not in cmd
    assert marker.endswith("backends/rc-diffusiondb-r250/diskann.npz")
    assert keep == [marker.replace("npz", "json")]


def test_runs_change_only_r_and_labels(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p74-r250-runs")
    assert run.cells("laion") == [("rc-diffusiondb", 0.01), ("rc-diffusiondb", 0.1)]
    [(name, sets)] = run.jobs("laion", "rc-diffusiondb", 0.1, 8)
    assert name == "rc-diffusiondb_b0.1_R250_s0"
    arm = lib.parse(common.run_command(sets))
    base = lib.parse(common.run_command(["preset=final"] + common.base_sets(
        "rc-diffusiondb", 0.1, "/x", None, 8, seed=0, variant=run.DEEP.variant("laion"))))
    assert (arm.R, arm.max_ball_k) == (250, 200)
    assert arm.backend_file.endswith("backends/rc-diffusiondb-r250/diskann.npz")
    changed = {k for k, v in vars(arm).items() if k not in ("out", "R", "max_ball_k", "backend_file") and v != getattr(base, k)}
    assert not changed
