import importlib.util
import json
from pathlib import Path

import pytest

import overbudget_check
import rerun_v14 as rv

ROUNDS = Path(__file__).parent.parent.parent / "scripts" / "rounds"


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROUNDS / name / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", ["u247-v14-untimed-seeds-triviaqa3", "u247m-v14-untimed-seeds-medrag"])
def test_seed_round_reuses_seed0_budgets_and_changes_only_seed(name):
    mod = load(name)
    jobs = dict(mod.jobs("triviaqa", "rerun-v14", 0.0, 8))
    assert len(jobs) == 6
    for name, sets in jobs.items():
        base = rv.pick(job=name.replace("_s1", "_s0").replace("_s2", "_s0"))[0]
        seed = name[-1]
        assert f"seed={seed}" in sets and "seed=0" not in sets
        assert f"budget={base['new_budget']}" in sets
        assert any(s.startswith("out=") and s.endswith(name) for s in sets)
    assert mod.post("triviaqa", "rerun-v14", 0.0, 8)[-1][0] == "overbudget_check"


def test_overbudget_check_flags_excess(tmp_path, monkeypatch):
    vec_bytes = 3076
    m_bytes = 0.01 * 10_000_000 * vec_bytes
    run = dict(log=[dict(n=10, served=0, charged_bytes=dict(a=m_bytes - 1000), aux_bytes=dict(cand_ids=5000))])
    job = tmp_path / "triviaqa-ip-0.6_x_s1"
    job.mkdir()
    (job / "ogreedy.json").write_text(json.dumps(run))
    row = overbudget_check.check_job(job, "triviaqa", 0.01, 0.0098)
    assert row["over_budget"] and row["excess_over_m"] > 0 and row["second_pass_budget"] < 0.0098
    assert overbudget_check.check_job(tmp_path / "missing", "triviaqa", 0.01, 0.0098) is None


def test_batchdouble_round_seeds_and_budget():
    mod = load("u248m-v14-untimed-batchdouble-medrag")
    jobs = dict(mod.jobs("medrag", "rerun-v14", 0.0, 8))
    assert sorted(jobs) == ["medrag-ip-100k_batch_double_s1", "medrag-ip-100k_batch_double_s2"]
    for name, sets in jobs.items():
        assert "budget=0.000891637" in sets and f"seed={name[-1]}" in sets and "batch=2000" in sets
    assert "0.001" in mod.post("medrag", "rerun-v14", 0.0, 8)[-1][1]
