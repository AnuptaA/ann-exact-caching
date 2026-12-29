import importlib.util
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def test_lance3_round_reruns_untimed_three_seeds(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    path = ROUNDS / "u135-recal-state-spacev-lance3" / "jobs.py"
    spec = importlib.util.spec_from_file_location("u135_t", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not hasattr(mod, "post")
    got = {}
    for cell, budget in mod.cells("spacev"):
        for name, sets in mod.jobs("spacev", cell, budget, 8):
            got[name] = sets
    assert sorted(got) == [f"spacev-aker-{z}_R100_lancepq_s{i}" for z in ("0.6", "0.99") for i in range(3)]
    for name, sets in got.items():
        budget = float(next(s for s in sets if s.startswith("budget=")).split("=")[1])
        assert 0.0076 < budget < 0.0085
        assert "core_shell_code=pq" in sets and "R=100" in sets
