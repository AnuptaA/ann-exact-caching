import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def parsed(run, dataset, cell, budget):
    return {name.rsplit("_", 2)[1]: lib.parse(common.run_command(sets)) for name, sets in run.jobs(dataset, cell, budget, 8)}


def test_cells(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p40b-decomp-jd")
    assert run.cells("spacev") == [("spacev-aker-0.6", 0.01), ("spacev-aker-0.6", 0.1)]
    assert run.cells("laion") == [("rc-diffusiondb", 0.1)] and run.cells("triviaqa") == [("triviaqa-ip-0.99", 0.1)]
    assert run.cells("medrag") == []


def test_v9_arm_is_the_v9_preset_in_bytes(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p40b-decomp-jd")
    v9 = parsed(run, "laion", "rc-diffusiondb", 0.1)["v9acct"]
    assert (v9.shell_balls, v9.f, v9.min_neff, v9.core_shell_code) == (10, 0.85, 0.0, "sq")
    assert (v9.delete_rule, v9.insert_check) == ("oracle", "linear")
    assert (v9.memory_accounting, v9.pool_dtype, v9.graph_m, v9.center_graph_m) == ("bytes", "native", 16, 16)
    assert (v9.R, v9.max_ball_k, v9.budget, v9.seed) == (128, 100, 0.1, 0)


def test_final_arm_changes_only_r(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p40b-decomp-jd")
    final = parsed(run, "triviaqa", "triviaqa-ip-0.99", 0.1)["finalr"]
    assert (final.R, final.max_ball_k) == (500, 500)
    assert (final.shell_balls, final.f, final.min_neff, final.core_shell_code) == (30, 0.99, 100.0, "pq")
    base = lib.parse(common.run_command(["preset=final"] + common.base_sets(
        "triviaqa-ip-0.99", 0.1, "/x", None, 8, seed=0, variant=run.DEEP.variant("triviaqa"))))
    changed = {k for k, v in vars(final).items() if k not in ("out", "R", "max_ball_k") and v != getattr(base, k)}
    assert not changed


def test_spacev_has_no_final_arm(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p40b-decomp-jd")
    arms = parsed(run, "spacev", "spacev-aker-0.6", 0.01)
    assert list(arms) == ["v9acct"] and (arms["v9acct"].R, arms["v9acct"].max_ball_k) == (100, 50)
    assert run.expected("spacev", "spacev-aker-0.6", 0.01)[0] == "spacev-aker-0.6_b0.01_v9acct_s0/ogreedy.json"
