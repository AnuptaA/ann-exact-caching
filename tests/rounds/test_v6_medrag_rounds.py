"""MedRAG reruns under final-v6 (p92 to p98): every run carries the v6 preset, the rule's R and max_ball_k (128 and 100), and its own round name."""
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

import baselines
import common
import v6wrap

ROUNDS = ("p92-headline-v6", "p93-tsweep-v6", "p94-vark-v6", "p95-ablations-v6", "p96-sensitivity-v6", "p97-drift-v6",
          "p98-drift-extra-v6")
CELL = "medrag-ip-100k"


@pytest.fixture
def v6_env(tmp_path, monkeypatch):
    tuning = tmp_path / "tuning.json"
    tuning.write_text(json.dumps({"stage1": {"ef": 64}}))
    monkeypatch.setattr(common, "tuning_input", lambda *a, **k: str(tuning))
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 128)
    monkeypatch.setattr(baselines, "tuned", lambda *a, **k: None)
    yield
    v6wrap.restore()


def load(rnd):
    spec = importlib.util.spec_from_file_location("jobs", REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def all_runs(mod):
    out = []
    for cell, budget in mod.cells("medrag"):
        out += mod.jobs("medrag", cell, budget, 4)
        if hasattr(mod, "post"):
            out += [(n, c.split()) for n, c, *_ in mod.post("medrag", cell, budget, 4) if "online_sim" in c]
    return out


def option(sets, key):
    hits = [s.split("=", 1)[1] for s in sets if s.startswith(key + "=")]
    return hits[-1] if hits else None


@pytest.mark.parametrize("rnd", ROUNDS)
def test_runs_use_the_v6_rule(v6_env, rnd):
    mod = load(rnd)
    runs = all_runs(mod)
    assert runs
    for name, sets in runs:
        flat = " ".join(sets)
        assert "preset=final-v6" in flat or "--abstain-restart" in flat, name
        assert f"/{rnd}/" in flat, name


@pytest.mark.parametrize("rnd", ("p92-headline-v6", "p93-tsweep-v6", "p96-sensitivity-v6"))
def test_depth_is_128_with_cap_100(v6_env, rnd):
    for name, sets in all_runs(load(rnd)):
        assert "R=128" in sets and "max_ball_k=100" in sets, name


def test_ablations_include_the_corrected_oracle(v6_env):
    mod = load("p95-ablations-v6")
    runs = dict(all_runs(mod))
    oracle = next(sets for name, sets in runs.items() if "_oracle_" in name)
    assert "oracle_serve=True" in oracle and "debt_budget=0" in oracle and "debt_auto=False" in oracle
    exact = next(sets for name, sets in runs.items() if "_exact_" in name)
    assert "R=100" in exact and "max_ball_k=50" in exact
    assert len({name for name in runs}) == 9


def test_drift_runs_only_recal_arms(v6_env):
    mod = load("p97-drift-v6")
    steps = mod.post("medrag", CELL, 0.001, 4)
    assert [n for n, *_ in steps] == [f"{CELL}_drift_none_s0", f"{CELL}_drift_debt_s0"]
    assert "qvcache" not in " ".join(c for _, c, *_ in steps)
    assert all("--abstain-restart" in c and "--R 128" in c and "--max-ball-k 100" in c for _, c, *_ in steps)
