import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


@pytest.fixture
def run(monkeypatch, tmp_path):
    for name in ("base_sets", "run_command"):
        monkeypatch.setattr(common, name, getattr(common, name))
    monkeypatch.setattr(common, "cell_search_list", {"spacev-aker-0.6": 128}.get)
    lib.tuned_repo(tmp_path, monkeypatch)
    return lib.load_jobs("pbc3-v13-spacev-multishift")


def parsed(sets):
    return vars(lib.parse(common.run_command(sets)))


def test_job_is_the_headline_job_with_only_the_stream_changed(run):
    final = dict(run.load(run.SOURCE).jobs("spacev", run.CELL, run.BUDGET, 8))
    (name, sets), = run.jobs("spacev", run.CELL, run.BUDGET, 8)
    base, arm = parsed(final["spacev-aker-0.6_b0.01_s0"]), parsed(sets)
    assert arm.pop("stream") == "multishift" and base.pop("stream") == "trace"
    arm.pop("out"), base.pop("out")
    assert arm == base
    assert arm["seed"] == 0 and arm["budget"] == 0.01 and (arm["R"], arm["max_ball_k"]) == (128, 100)
    assert arm["core_seq_build"] and arm["abstain_restart"]
    assert name == "spacev-aker-0.6_b0.01_multishift_s0"


def test_only_spacev_has_a_cell(run):
    assert [run.cells(d) for d in ("laion", "triviaqa", "medrag")] == [[], [], []]
    assert "pbc3-v13-spacev-multishift" > "pbc2-v13-noshell-true"
