"""p87a-dry-noise and p88-noise-test: run-to-run spread with identical settings."""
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
    path = REPO / "scripts" / "rounds" / "p88-noise-test" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p88_jobs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tuned_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    mod = load()
    for cell, budget in [(c, mod.BUDGET) for c in mod.ARMS] + mod.DRY_CELLS:
        path = tmp_path / common.tuning_file(cell, budget, "native_m16")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"stage1": {"ef": 32}}))
    return tmp_path


def test_round_files():
    for rnd in ("p87a-dry-noise", "p88-noise-test"):
        assert (REPO / "scripts" / "rounds" / rnd / "BRANCH").read_text().strip() == "recal"
    assert 'ROUNDS="p88-noise-test"' in (REPO / "scripts/rounds/p87a-dry-noise/spacev.sh").read_text()


@pytest.mark.real_tuning
def test_two_one_thread_runs_and_three_flag_off_reruns(tuned_repo):
    mod = load()
    jobs = [j for cell, b in mod.cells("spacev") for j in mod.jobs("spacev", cell, b, 8)]
    assert len(jobs) == 5
    one = [s for n, s in jobs if "_thr1_" in n]
    assert len(one) == 2 and all("core_threads=1" in s and "seed=0" in s for s in one)
    rest = [s for n, s in jobs if "_off_" in n]
    assert len(rest) == 3 and all("core_threads=8" in s for s in rest)
    assert all("abstain_restart=False" in s and "preset=final" in s for _, s in jobs)


@pytest.mark.real_tuning
def test_dry_uses_the_small_prefix(tuned_repo, monkeypatch):
    mod = load()
    monkeypatch.setattr(common, "DRY", True)
    assert mod.cells("spacev") == mod.DRY_CELLS and mod.cells("laion") == []
    assert len(mod.jobs("spacev", *mod.DRY_CELLS[0], 8)) == 2
