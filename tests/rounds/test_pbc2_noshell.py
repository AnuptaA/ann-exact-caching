import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common

TUNED_L = {"spacev-aker-0.6": 128, "spacev-aker-0.99": 100, "rc-diffusiondb": 512, "triviaqa-ip-0.6": 1250,
           "triviaqa-ip-0.99": 1250, "medrag-ip-100k": 128}


@pytest.fixture
def run(monkeypatch, tmp_path):
    for name in ("base_sets", "run_command"):
        monkeypatch.setattr(common, name, getattr(common, name))
    monkeypatch.setattr(common, "cell_search_list", TUNED_L.get)
    lib.tuned_repo(tmp_path, monkeypatch)
    return lib.load_jobs("pbc2-v13-noshell-true")


def parsed(sets):
    return vars(lib.parse(common.run_command(sets)))


def test_arm_is_the_final_job_plus_no_shells(run):
    n = 0
    for dataset in ("spacev", "laion", "triviaqa", "medrag"):
        for cell, budget in run.cells(dataset):
            final = dict(run.load(run.SOURCE[cell][0]).jobs(dataset, cell, budget, 8))
            (name, sets), = run.jobs(dataset, cell, budget, 8)
            ref = final[f"{cell}_b{budget:g}_s0"]
            assert [s for s in sets if not s.startswith("out=")] == [s for s in ref if not s.startswith("out=")] + ["no_shells=true"]
            arm, base = parsed(sets), parsed(ref)
            assert arm.pop("no_shells") is True and base.pop("no_shells") is False
            arm.pop("out"), base.pop("out")
            assert arm == base
            assert arm["seed"] == 0 and arm["budget"] == budget < 1
            assert name == f"{cell}_b{budget:g}_noshell_s0"
            n += 1
    assert n == 6


def test_round_sorts_after_pbc1_and_its_dry_round_before_it():
    assert "pbc2-dry-v13-noshell" > "pbc1-v13-exact-backend" and "pbc2-dry-v13-noshell" < "pbc2-v13-noshell-true"
