import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def hit_runs(run, dataset, cell, budget):
    return {name: lib.parse(common.run_command(sets)) for name, sets in run.jobs(dataset, cell, budget, 8)
            if name.startswith(cell)}


def test_cells(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p72-r-sweep")
    assert run.cells("triviaqa") == [("triviaqa-ip-0.6", 0.01), ("triviaqa-ip-0.6", 0.1),
                                     ("triviaqa-ip-0.99", 0.01), ("triviaqa-ip-0.99", 0.1)]
    assert run.cells("laion") == [("rc-diffusiondb", 0.01)]
    assert run.cells("spacev") == run.cells("medrag") == []


def test_arms_change_only_r(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p72-r-sweep")
    arms = hit_runs(run, "triviaqa", "triviaqa-ip-0.6", 0.01)
    assert sorted(a.R for a in arms.values()) == [128, 250, 500]
    assert {a.R: a.max_ball_k for a in arms.values()} == {128: 100, 250: 200, 500: 500}
    base = lib.parse(common.run_command(["preset=final"] + common.base_sets(
        "triviaqa-ip-0.6", 0.01, "/x", None, 8, seed=0, variant=run.DEEP.variant("triviaqa"))))
    for arm in arms.values():
        changed = {k for k, v in vars(arm).items() if k not in ("out", "R", "max_ball_k") and v != getattr(base, k)}
        assert not changed


def test_p40b_arms_are_not_repeated(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p72-r-sweep")
    arms = hit_runs(run, "triviaqa", "triviaqa-ip-0.99", 0.1)
    assert sorted(a.R for a in arms.values()) == [128, 250]
    assert [a.R for a in hit_runs(run, "laion", "rc-diffusiondb", 0.01).values()] == [128]


def test_ef1_check_writes_new_files(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p72-r-sweep")
    state = [(n, s) for n, s in run.jobs("triviaqa", "triviaqa-ip-0.6", 0.1, 8) if n.startswith("state_")]
    assert len(state) == 1
    parsed = lib.parse(common.run_command(state[0][1]))
    assert (parsed.R, parsed.max_ball_k) == (500, 500)
    assert "_R500" in parsed.save_state
    steps = run.post("triviaqa", "triviaqa-ip-0.6", 0.1, 8)
    assert len(steps) == 1 and steps[0][2].endswith("b0.1_f32_m16_R500.json")
    assert run.jobs("laion", "rc-diffusiondb", 0.01, 8) and not run.post("laion", "rc-diffusiondb", 0.01, 8)


def test_expected_lists_hit_runs_only(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p72-r-sweep")
    assert run.expected("triviaqa", "triviaqa-ip-0.6", 0.01)[0] == "triviaqa-ip-0.6_b0.01_R128_s0/ogreedy.json"
    assert len(run.expected("triviaqa", "triviaqa-ip-0.99", 0.1)) == 8
