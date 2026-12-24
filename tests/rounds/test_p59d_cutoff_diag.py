"""p59c-dry-cutoffdiag and p59d-cutoff-diag: cutoff diagnostic runs."""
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
    path = REPO / "scripts" / "rounds" / "p59d-cutoff-diag" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p59d_jobs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tuned_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    mod = load()
    for cell, budget in mod.CELLS + mod.DRY_CELLS:
        path = tmp_path / common.tuning_file(cell, budget, "native_m16")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"stage1": {"ef": 32}}))
    return tmp_path


def test_round_files():
    for rnd in ("p59c-dry-cutoffdiag", "p59d-cutoff-diag"):
        d = REPO / "scripts" / "rounds" / rnd
        assert (d / "BRANCH").read_text().strip() == "recal"
        assert (d / "spacev.sh").exists()
    assert 'ROUNDS="p59d-cutoff-diag"' in (REPO / "scripts/rounds/p59c-dry-cutoffdiag/spacev.sh").read_text()


def all_jobs(mod, cell_list):
    return [j for cell, budget in cell_list for j in mod.jobs("spacev", cell, budget, 4)]


@pytest.mark.real_tuning
def test_four_runs_two_arms(tuned_repo):
    mod = load()
    jobs = all_jobs(mod, mod.CELLS)
    assert len(jobs) == 4
    assert all(b < 1.0 for _, b in mod.CELLS)
    off = [sets for name, sets in jobs if name.endswith("_nodebt_s0")]
    on = [sets for name, sets in jobs if name.endswith("_debt_s0")]
    assert len(off) == len(on) == 2
    for sets in off:
        assert "debt_budget=0" in sets and "debt_auto=False" in sets
    for sets in on:
        assert not any(s.startswith("debt_") for s in sets)
    assert all("preset=final" in sets for _, sets in jobs)


@pytest.mark.real_tuning
def test_dry_uses_the_small_prefix(tuned_repo, monkeypatch):
    mod = load()
    monkeypatch.setattr(common, "DRY", True)
    assert mod.cells("spacev") == mod.DRY_CELLS
    assert mod.cells("laion") == []
