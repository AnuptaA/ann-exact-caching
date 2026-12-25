import json

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


@pytest.fixture
def run(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)
    monkeypatch.setattr(common, "DRY", False)
    monkeypatch.setattr(common, "RUNS", tmp_path / "runs")
    table = {f"rc-diffusiondb@{b:g}": {a: f"/x/{a}_{b:g}.json" for a in ("aker", "proximity", "qvcache")} for b in (0.01, 0.1)}
    manifest = tmp_path / "timed_arms.json"
    manifest.write_text(json.dumps(table))
    monkeypatch.setenv("RECAL_BASELINE_ARMS", str(manifest))
    return lib.load_jobs("pa8-v6-latency")


def steps(run, budget):
    return {s[0]: s for s in run.post("laion", "rc-diffusiondb", budget, 8)}


def test_ours_step_uses_rule_and_old_latency(run):
    got = steps(run, 0.01)
    cmd = got["rc-diffusiondb_b0.01_ours"][1]
    assert "--R 250" in cmd or "R=250" in cmd or " 250 " in cmd
    assert "p01e-latency/laion/rc-diffusiondb_base/backend_deep_lat.npy" in cmd
    assert "pa8-v6-latency/laion/rc-diffusiondb_b0.01_ours" in cmd
    assert "final-v6" in cmd or "abstain" in cmd


def test_phi_steps_only_at_decision_budget(run):
    assert len(steps(run, 0.01)) == 1 + 3 * 2
    assert "rc-diffusiondb_b0.003_ours" in steps(run, 0.003) and len(steps(run, 0.003)) == 1


def test_replay_all_after_last_budget_with_k_deep(run):
    got = steps(run, 0.1)
    cmd = got["rc-diffusiondb_replay_all"][1]
    assert "--k-deep 250" in cmd and "--check" in cmd and "p01e-latency/laion/rc-diffusiondb_nodes_check" in cmd
    for arm in ("aker@0.01", "proximity@0.1", "qvcache@0.1", "ours@0.01", "none"):
        assert f"--arm {arm}" in cmd or arm in cmd


def test_expected_lists_new_round_files(run):
    assert "rc-diffusiondb_replay_all/replay.json" in run.expected("laion", "rc-diffusiondb", 0.1)
    assert "rc-diffusiondb_b0.01_phi0.25_replay/replay.json" in run.expected("laion", "rc-diffusiondb", 0.01)
