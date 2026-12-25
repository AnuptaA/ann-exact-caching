"""p80a-dry-abstain and p81-abstain-restart: the abstention restart runs."""
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
os.environ["RECAL_REPO"] = str(REPO)

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")
sys.path.insert(0, str(REPO / "scripts" / "rounds"))

import common


def load():
    path = REPO / "scripts" / "rounds" / "p81-abstain-restart" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p81_jobs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tuned_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    mod = load()
    for cell, budget in [(c, mod.BUDGET) for c in mod.SEEDS] + mod.DRY_CELLS:
        path = tmp_path / common.tuning_file(cell, budget, "native_m16")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"stage1": {"ef": 32}}))
    return tmp_path


def test_round_files():
    for rnd in ("p80a-dry-abstain", "p81-abstain-restart"):
        d = REPO / "scripts" / "rounds" / rnd
        assert (d / "BRANCH").read_text().strip() == "recal"
    assert (REPO / "scripts/rounds/p81-abstain-restart/spacev.sh").exists()
    assert 'ROUNDS="p81-abstain-restart"' in (REPO / "scripts/rounds/p80a-dry-abstain/spacev.sh").read_text()


@pytest.mark.real_tuning
def test_runs_use_the_final_preset_with_the_flag(tuned_repo):
    mod = load()
    jobs = [j for cell, b in mod.cells("spacev") for j in mod.jobs("spacev", cell, b, 4)]
    assert len(jobs) == 4
    assert {n.split("_restart_")[1] for n, _ in jobs} == {"s0", "s1", "s2"}
    for _, sets in jobs:
        assert "preset=final" in sets and "abstain_restart=True" in sets
        assert not any(s.startswith("debt_") for s in sets)
        assert "budget=0.01" in sets


@pytest.mark.real_tuning
def test_dry_uses_the_small_prefix(tuned_repo, monkeypatch):
    mod = load()
    monkeypatch.setattr(common, "DRY", True)
    assert mod.cells("spacev") == mod.DRY_CELLS and mod.cells("laion") == []
    assert len(mod.jobs("spacev", *mod.DRY_CELLS[0], 4)) == 1


def test_the_final_preset_leaves_the_flag_off():
    from simulations.approximate_hits import presets
    assert "abstain_restart" not in presets.PRESETS["final"]
