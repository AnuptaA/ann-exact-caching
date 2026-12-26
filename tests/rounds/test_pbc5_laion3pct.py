import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


@pytest.fixture
def run(monkeypatch, tmp_path):
    for name in ("base_sets", "run_command"):
        monkeypatch.setattr(common, name, getattr(common, name))
    monkeypatch.setattr(common, "cell_search_list", {"rc-diffusiondb": 512}.get)
    lib.tuned_repo(tmp_path, monkeypatch)
    return lib.load_jobs("pbc5-v13-laion3pct-r100c50")


def parsed(sets):
    return vars(lib.parse(common.run_command(sets)))


def test_jobs_are_the_headline_jobs_with_only_r_and_cap_changed(run):
    src = dict(run.load(run.SOURCE).jobs("laion", run.CELL, run.BUDGET, 8))
    mine = run.jobs("laion", run.CELL, run.BUDGET, 8)
    assert [n for n, _ in mine] == [f"rc-diffusiondb_b0.03_r100c50_s{s}" for s in range(3)]
    for seed, (name, sets) in enumerate(mine):
        base, arm = parsed(src[f"rc-diffusiondb_b0.03_s{seed}"]), parsed(sets)
        assert (base["R"], base["max_ball_k"]) == (250, 200) and (arm["R"], arm["max_ball_k"]) == (100, 50)
        for d in (arm, base):
            d.pop("R"), d.pop("max_ball_k"), d.pop("out")
        assert arm == base
        assert arm["seed"] == seed and arm["budget"] == 0.03 and arm["abstain_restart"] and arm["core_seq_build"]


def test_only_laion_has_a_cell(run):
    assert [run.cells(d) for d in ("spacev", "triviaqa", "medrag")] == [[], [], []]
    assert run.cells("laion") == [("rc-diffusiondb", 0.03)] and run.CAP < run.R
