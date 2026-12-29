import importlib.util
import sys
from pathlib import Path

ROUNDS = Path(__file__).resolve().parents[2] / "scripts" / "rounds"
sys.path.insert(0, str(ROUNDS))
import common  # noqa: E402
import v6rounds  # noqa: E402


def test_swap_points_at_lance_labels(monkeypatch):
    monkeypatch.setattr(common, "deep_for", lambda cell, *a, **k: (128, 100))
    orig = v6rounds.labels_file
    try:
        spec = importlib.util.spec_from_file_location("t13c_jobs", ROUNDS / "t13c-lance-spacev-rerun" / "jobs.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sets = ["preset=final", "R=100", "max_ball_k=50", "backend_file=x/backends/spacev-aker-0.6/lance.npz",
                "R=100", "max_ball_k=50"]
        out = v6rounds.to_v6(sets, "spacev-aker-0.6")
        assert f"backend_file={common.RES}/backends/spacev-aker-0.6-lance/lance.npz" in out
        assert out[-2:] == ["R=100", "max_ball_k=50"]
        assert mod.RUN == "t13c-lance-spacev-rerun"
    finally:
        v6rounds.labels_file = orig
