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

TIMED = ("p9zza-latency-v6", "p9zzb-replay-v6")
ROUNDS = ("p98za-headline-v6", "p98zb-tsweep-v6", "p98zc-vark-v6", "p98zd-ablations-v6", "p98ze-sensitivity-v6", "p98zf-drift-v6",
          "p98zg-drift-extra-v6", "p9zx1-headline-seeds-v6", "p9zx2-vark-k15-v6")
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


@pytest.mark.parametrize("rnd", ("p98za-headline-v6", "p98zb-tsweep-v6", "p98ze-sensitivity-v6"))
def test_depth_is_128_with_cap_100(v6_env, rnd):
    for name, sets in all_runs(load(rnd)):
        assert "R=128" in sets and "max_ball_k=100" in sets, name


def test_ablations_include_the_corrected_oracle(v6_env):
    mod = load("p98zd-ablations-v6")
    runs = dict(all_runs(mod))
    oracle = next(sets for name, sets in runs.items() if "_oracle_" in name)
    assert "oracle_serve=True" in oracle and "debt_budget=0" in oracle and "debt_auto=False" in oracle
    exact = next(sets for name, sets in runs.items() if "_exact_" in name)
    assert "R=100" in exact and "max_ball_k=50" in exact
    assert len({name for name in runs}) == 9


def test_drift_runs_only_recal_arms(v6_env):
    mod = load("p98zf-drift-v6")
    steps = mod.post("medrag", CELL, 0.001, 4)
    assert [n for n, *_ in steps] == [f"{CELL}_drift_none_s0", f"{CELL}_drift_debt_s0"]
    assert "qvcache" not in " ".join(c for _, c, *_ in steps)
    assert all("--abstain-restart" in c and "--R 128" in c and "--max-ball-k 100" in c for _, c, *_ in steps)


def test_latency_round_times_only_recal_arms(v6_env):
    mod = load("p9zza-latency-v6")
    steps = mod.post("medrag", CELL, 0.001, 4)
    names = [n for n, *_ in steps]
    assert names[0] == f"{CELL}_b0.001_ours"
    assert [f"{CELL}_b0.001_phi{p}_ours" for p in ("0.25", "0.5", "0.75")] == [n for n in names if n.endswith("_ours")][1:]
    assert not any(n.endswith("_node") or n.endswith("_base") or "nodes_check" in n for n in names)
    for name, cmd, *_ in steps:
        if name.endswith("_ours"):
            assert "--abstain-restart" in cmd and "--R 128" in cmd and "--max-ball-k 100" in cmd, name
            assert "/p01e-latency/medrag/" in cmd and "timing_compose" in cmd or "--timing-compose" in cmd, name
    last = mod.post("medrag", CELL, 0.003, 4)
    assert last[-1][0] == f"{CELL}_replay_ours"
    assert "--check" in last[-1][1] and "p01e-latency" in last[-1][1] and "/p9zza-latency-v6/" in last[-1][1]


def test_replay_round_reads_the_new_recal_runs(v6_env):
    mod = load("p9zzb-replay-v6")
    assert mod.F01.root("medrag").name == "medrag" and "p9zza-latency-v6" in str(mod.F01.root("medrag"))
    assert "p01e-latency" in str(mod.F01.check_path("medrag", CELL))


def test_headline_seeds_cover_the_other_budgets(v6_env):
    runs = dict(all_runs(load("p9zx1-headline-seeds-v6")))
    assert sorted(runs) == sorted(
        f"{CELL}_b{b:g}_s{s}" for b in (0.0003, 0.003) for s in (1, 2))


def test_vark_k15_uses_rule_depth(v6_env):
    runs = dict(all_runs(load("p9zx2-vark-k15-v6")))
    assert sorted(runs) == [f"{CELL}_k1_s0", f"{CELL}_k5_s0"]
    for name, sets in runs.items():
        assert "R=128" in sets and "max_ball_k=100" in sets, name


def test_restart_factors_arms(v6_env):
    mod = load("p9zx3-restart-factors-v6")
    runs = dict(all_runs(mod))
    assert len(runs) == 6 + 10
    for name, sets in runs.items():
        flat = " ".join(sets)
        assert f"/p9zx3-restart-factors-v6/" in flat
        assert ("R=128" in sets) == ("_Rnew_" in name) and ("max_ball_k=100" in sets) == ("_Rnew_" in name), name
        assert ("R=100" in sets and "max_ball_k=50" in sets) == ("_Rold_" in name), name
        expected_preset = "preset=final-v6" if name.split("_")[-2] == "on" else "preset=final"
        assert expected_preset in sets, name
    assert "target=0.95" in runs[f"{CELL}_b0.001_T0.95_Rnew_off_s0"]
    assert "budget=0.003" in runs[f"{CELL}_b0.003_T0.9_Rold_on_s2"]


V13 = ("p9zzm1-headline-v13", "p9zzm2-tsweep-v13", "p9zzm3-vark-v13", "p9zzm4-ablations-v13", "p9zzm5-sensitivity-v13",
       "p9zzm6-drift-v13", "p9zzm7-drift-extra-v13")


@pytest.mark.parametrize("rnd", V13)
def test_v13_rounds_use_v6_preset_and_own_folder(v6_env, rnd):
    runs = all_runs(load(rnd))
    assert runs
    for name, sets in runs:
        flat = " ".join(sets)
        assert "preset=final-v6" in flat or "--abstain-restart" in flat, name
        assert f"/{rnd}/" in flat or "/p21-drift-extra/" in flat, name


def test_v13_headline_has_three_seeds_at_every_budget(v6_env):
    runs = dict(all_runs(load("p9zzm1-headline-v13")))
    assert sorted(runs) == sorted(f"{CELL}_b{b:g}_s{s}" for b in (0.001, 0.0003, 0.003) for s in (0, 1, 2))
    assert all("R=128" in sets and "max_ball_k=100" in sets for sets in runs.values())


def test_v13_vark_uses_rule_depth_for_small_k(v6_env):
    runs = dict(all_runs(load("p9zzm3-vark-v13")))
    assert sorted(runs) == sorted(f"{CELL}_k{k}_s0" for k in (1, 5, 100))
    for k in (1, 5):
        assert "R=128" in runs[f"{CELL}_k{k}_s0"] and "max_ball_k=100" in runs[f"{CELL}_k{k}_s0"]
    assert "R=500" in runs[f"{CELL}_k100_s0"]


def test_v13_updates_run_only_recal_arms_on_exact_backend(v6_env):
    mod = load("p9zzm8-updates-tq-v13")
    runs = [job for cell, budget in mod.cells("triviaqa") for job in mod.jobs("triviaqa", cell, budget, 4)]
    assert len(runs) == 12
    for name, sets in runs:
        assert "preset=final-v6" in sets and "R=100" in sets and "max_ball_k=50" in sets, name
        assert not any(s.startswith("backend_file=") for s in sets), name
    assert mod.post("triviaqa", "triviaqa-ip-0.6", 0.01, 1) == []
    assert all("aker" not in f and "prox" not in f for f in mod.expected("triviaqa", "triviaqa-ip-0.6", 0.01))


def test_v13_lance_keeps_old_depth_with_restart(v6_env, monkeypatch):
    mod = load("p9zzm9-lance-v13")
    monkeypatch.setattr(mod.P13, "ensure_pq", lambda cell: None)
    monkeypatch.setattr(mod.P13, "lat_file", lambda cell: "scripts/rounds/common.py")
    monkeypatch.setattr(common, "require_own_latency", lambda path: None)
    runs = all_runs(mod)
    assert runs
    for name, sets in runs:
        flat = " ".join(sets)
        assert "preset=final-v6" in flat or "--abstain-restart" in flat, name
        assert ("R=100" in flat or "--R 100" in flat) and ("max_ball_k=50" in flat or "--max-ball-k 50" in flat), name
        assert "R=128" not in flat and "--R 128" not in flat, name
        assert "/p9zzm9-lance-v13/" in flat, name


def test_captune_arms(v6_env):
    runs = dict(all_runs(load("p9zzm7a-captune-medrag-v13")))
    assert len(runs) == 9
    for name, sets in runs.items():
        assert "preset=final-v6" in sets and "budget=0.003" in sets and "/p9zzm7a-captune-medrag-v13/" in " ".join(sets), name
        old = "_R100_cap50_" in name
        assert ("R=100" in sets and "max_ball_k=50" in sets) == old, name
        assert ("R=128" in sets and "max_ball_k=100" in sets) == (not old), name
        assert ("max_queries=40000" in sets) == ("_p40k_" in name), name
    assert not any("_R128_cap100_full_" in n for n in runs)
