"""p92 to p97 v6 rounds: TriviaQA untimed reruns on the final-v6 preset."""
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

ROUNDS = ("p92-tsweep-v6", "p93-vark-v6", "p94-ablations-v6", "p94b-oracle-v6", "p95-sensitivity-v6",
          "p96-drift-v6", "p97-drift-extra-v6")


def load(rnd):
    path = REPO / "scripts" / "rounds" / rnd / "jobs.py"
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tuned(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    monkeypatch.setattr(common, "base_sets", common.base_sets)
    monkeypatch.setattr(common, "run_command", common.run_command)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 1250)
    for cell in ("triviaqa-ip-0.6", "triviaqa-ip-0.99"):
        for b in (0.01, 0.1, 0.03, 0.003):
            for variant in ("f32_m16", "f32_m16_k100"):
                path = tmp_path / common.tuning_file(cell, b, variant)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"stage1": {"ef": 32}}))
    return tmp_path


def test_round_files():
    for rnd in ROUNDS:
        assert (REPO / "scripts/rounds" / rnd / "BRANCH").read_text().strip() == "recal"
        assert (REPO / "scripts/rounds" / rnd / "triviaqa.sh").exists()


@pytest.mark.real_tuning
@pytest.mark.parametrize("rnd", ROUNDS[:-2])
def test_jobs_use_the_preset_and_the_rule(tuned, rnd):
    mod = load(rnd)
    assert mod.RUN == rnd
    jobs = [j for cell, b in mod.cells("triviaqa") for j in mod.jobs("triviaqa", cell, b, 4)]
    assert jobs
    for name, sets in jobs:
        assert sets[0] == "preset=final-v6" and "preset=final" not in sets
        assert rnd in " ".join(sets)
        if any(s.startswith("backend_file=") for s in sets) and "k=100" not in sets:
            assert "R=250" in sets and "max_ball_k=200" in sets
    assert mod.expected("triviaqa", *mod.cells("triviaqa")[0])


@pytest.mark.real_tuning
def test_vark_uses_the_rule_for_small_k(tuned):
    mod = load("p93-vark-v6")
    cell, budget = mod.cells("triviaqa")[0]
    by_name = dict(mod.jobs("triviaqa", cell, budget, 4))
    sets = by_name[mod.SRC.run_name(cell, 5, 0)]
    assert "R=250" in sets and "max_ball_k=100" in sets
    assert mod.k_sets(1, cell)[3:5] == ["R=250", "max_ball_k=200"]


@pytest.mark.real_tuning
def test_oracle_has_no_debt_budget(tuned):
    mod = load("p94b-oracle-v6")
    cell, budget = mod.cells("triviaqa")[0]
    for name, sets in mod.jobs("triviaqa", cell, budget, 4):
        assert "debt_budget=0" in sets


@pytest.mark.real_tuning
def test_drift_commands_use_the_preset(tuned):
    for rnd in ("p96-drift-v6", "p97-drift-extra-v6"):
        mod = load(rnd)
        cell, budget = mod.cells("triviaqa")[0]
        try:
            steps = mod.post("triviaqa", cell, budget, 4)
        except SystemExit:
            continue
        commands = [s[1] for s in steps if "online_sim" in s[1]]
        assert commands
        assert all("--abstain-restart" in c for c in commands)
