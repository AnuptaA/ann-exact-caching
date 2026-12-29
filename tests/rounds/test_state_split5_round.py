import importlib.util
import re
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def test_second_pass_budget(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)
    spec = importlib.util.spec_from_file_location("u142_t", ROUNDS / "u142-recal-state-spacev-split5" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    steps = mod.post("spacev", "spacev-aker-0.99", 0.01, 8)
    assert len(steps) == 3 and all("timing" not in s[1] for s in steps)
    budget = float(re.search(r"--budget (\S+)", steps[0][1]).group(1))
    assert budget == pytest.approx(0.000720142, abs=2e-9)
