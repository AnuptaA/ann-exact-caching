import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
import baseline_settings as bs
ROUND = Path(__file__).resolve().parents[2] / "scripts" / "rounds" / "pbc7b-aker-budget-rerun"


def load_run_cell():
    spec = importlib.util.spec_from_file_location("pbc7b_run_cell", ROUND / "run_cell.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def jobs(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    return lib.load_jobs("pbc7b-aker-budget-rerun")


def test_first_scale_targets_995_of_original_ratio():
    rc = load_run_cell()
    assert rc.first_scale("spacev-aker-0.6", 0.1, "full") == pytest.approx(0.995 / 1.0367)
    assert rc.first_scale("triviaqa-ip-0.99", 0.03, "full") == pytest.approx(0.9525, abs=1e-3)
    assert rc.next_scale(0.9, {"aker": 1.05, "prox": 1.02}) == pytest.approx(0.9 * 0.995 / 1.05)
    assert rc.accepted({"aker": 1.01, "prox": 0.9}, 1.01)
    assert not rc.accepted({"aker": 1.0101, "prox": 0.9}, 1.01)


def fake_attempts(rc, monkeypatch, tmp_path, outcomes):
    monkeypatch.setattr(common, "RUNS", tmp_path)
    seen = []

    def run_attempt(dataset, cell, budget, kind, n, scale, work):
        seen.append(scale)
        for mode in rc.MODES:
            (work / mode / "out").mkdir(parents=True)
        return outcomes[n - 1]

    monkeypatch.setattr(rc, "run_attempt", run_attempt)
    return seen


def test_second_attempt_shrinks_from_observed_charge(monkeypatch, tmp_path):
    rc = load_run_cell()
    seen = fake_attempts(rc, monkeypatch, tmp_path, [{"aker": 1.03, "prox": 1.0}, {"aker": 1.0, "prox": 0.99}])
    assert rc.run("spacev", "spacev-aker-0.6", 0.1, "full", 1.01) == 0
    assert seen[1] == pytest.approx(seen[0] * 0.995 / 1.03)
    root = rc.step_dir("spacev", "spacev-aker-0.6", 0.1, "full")
    assert json.loads((root / "result.json").read_text())["accepted"] == 2
    assert (root / "aker" / "out").is_dir() and (root / "prox" / "out").is_dir()
    assert (root / "attempt1" / "aker" / "out").is_dir()


def test_fails_after_two_attempts(monkeypatch, tmp_path):
    rc = load_run_cell()
    fake_attempts(rc, monkeypatch, tmp_path, [{"aker": 1.03, "prox": 1.0}, {"aker": 1.02, "prox": 1.0}])
    assert rc.run("laion", "rc-diffusiondb", 0.03, "full", 1.01) == 1
    root = rc.step_dir("laion", "rc-diffusiondb", 0.03, "full")
    assert (root / "FAILED.json").exists() and not (root / "result.json").exists()


def test_steps(jobs, monkeypatch):
    steps = jobs.post("triviaqa", "triviaqa-ip-0.99", 0.03, 8)
    assert [s[0] for s in steps] == ["triviaqa-ip-0.99_b0.03_rerun_timed"]
    assert all(common.is_timed_step(s[0]) for s in steps)
    assert steps[0][2].endswith("result.json")
    med = jobs.post("medrag", "medrag-ip-100k", 0.001, 8)
    assert [s[0] for s in med] == ["medrag-ip-100k_b0.001_shift_rerun_timed"]
    assert "--kind shift" in med[0][1]


def test_tag_and_scale_env(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.delenv("RECAL_AKER_TAG", raising=False)
    plain = bs.tuned_path("aker", "rc-diffusiondb", 0.03)
    monkeypatch.setenv("RECAL_AKER_TAG", "_pbc7r1")
    tagged = bs.tuned_path("aker", "rc-diffusiondb", 0.03)
    assert plain != tagged and "_pbc7r1" in str(tagged)
    assert bs.aker_tune_dir() != Path(str(bs.aker_tune_dir()).replace("_pbc7r1", ""))


def test_replay_arms_swap_only_the_rerun_budget(jobs, monkeypatch):
    table = {"spacev-aker-0.6@0.01": {"aker": "/o/a1", "proximity": "/o/p1", "qvcache": "/o/q1"}}
    monkeypatch.setattr(jobs.p06b_module(), "derive_table", lambda dataset: table)
    monkeypatch.setattr(jobs.p06b_module().F01, "replay_budgets", lambda dataset, cell: [0.01, 0.1])
    _, arms = jobs.replay_arms("spacev", "spacev-aker-0.6", 0.1)
    named = [a.split("=")[0] for a in arms]
    assert named == ["none", "ours@0.01", "aker@0.01", "proximity@0.01", "qvcache@0.01", "ours@0.1", "aker@0.1", "proximity@0.1"]
    assert "/o/a1" in arms[2] and "pbc7b-aker-budget-rerun" in arms[-1] and "/prox/out/aker.json" in arms[-1]
