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
    spec = importlib.util.spec_from_file_location("u137_t", ROUNDS / "u137-recal-state-spacev-split3" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    steps = {}
    for cell, budget in mod.cells("spacev"):
        steps.update({s[0]: s for s in mod.post("spacev", cell, budget, 8)})
    want = [f"spacev-aker-{z}_b0.01_phi{p}_ours_s{i}" for z, ps in (("0.6", ("0.5", "0.75")), ("0.99", ("0.25", "0.5", "0.75")))
            for p in ps for i in range(3)]
    assert sorted(steps) == sorted(want)
    for i in range(3):
        assert f"--seed {i}" in steps[f"spacev-aker-0.6_b0.01_phi0.5_ours_s{i}"][1]
    for name, step in steps.items():
        assert "timing_" not in step[1] and "u137-recal-state-spacev-split3" in step[1]
    got = {n: float(re.search(r"--budget (\S+)", st[1]).group(1)) for n, st in steps.items()}
    assert got["spacev-aker-0.6_b0.01_phi0.5_ours_s0"] == pytest.approx(0.00248309, abs=1e-8)
    assert got["spacev-aker-0.99_b0.01_phi0.25_ours_s0"] == pytest.approx(0.000813561, abs=1e-8)
