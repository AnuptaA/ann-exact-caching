import importlib.util
import re
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def test_split_round_is_untimed_with_reduced_budgets(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)
    spec = importlib.util.spec_from_file_location("u129_t", ROUNDS / "u129-recal-state-spacev-split" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    steps = {}
    for cell, budget in mod.cells("spacev"):
        steps.update({s[0]: s for s in mod.post("spacev", cell, budget, 8)})
    assert sorted(steps) == [
        "spacev-aker-0.6_b0.01_phi0.5_ours", "spacev-aker-0.6_b0.01_phi0.75_ours",
        "spacev-aker-0.99_b0.01_phi0.25_ours", "spacev-aker-0.99_b0.01_phi0.5_ours",
        "spacev-aker-0.99_b0.01_phi0.75_ours"]
    for name, step in steps.items():
        assert "timing_" not in step[1] and "u129-recal-state-spacev-split" in step[1]
    got = {n: float(re.search(r"--budget (\S+)", st[1]).group(1)) for n, st in steps.items()}
    assert got["spacev-aker-0.6_b0.01_phi0.5_ours"] == pytest.approx(0.00248309, abs=1e-8)
    assert got["spacev-aker-0.99_b0.01_phi0.25_ours"] == pytest.approx(0.000813561, abs=1e-8)
