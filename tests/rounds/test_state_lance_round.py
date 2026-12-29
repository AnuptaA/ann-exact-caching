import importlib.util
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def test_lance_round_reruns_untimed_seed0_jobs_only(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    path = ROUNDS / "u127-recal-state-spacev-lance" / "jobs.py"
    spec = importlib.util.spec_from_file_location("u127_t", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not hasattr(mod, "post")
    got = {}
    for cell, budget in mod.cells("spacev"):
        for name, sets in mod.jobs("spacev", cell, budget, 8):
            got[name] = sets
    assert sorted(got) == ["spacev-aker-0.6_R100_lancepq_s0", "spacev-aker-0.99_R100_lancepq_s0"]
    for name, sets in got.items():
        budget = float(next(s for s in sets if s.startswith("budget=")).split("=")[1])
        assert 0.0076 < budget < 0.0085
        assert "core_shell_code=pq" in sets and "R=100" in sets
