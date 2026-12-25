import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUNDS = ("pa1-v6-headline", "pa2-v6-ablations", "pa3-v6-tsweep", "pa4-v6-sensitivity", "pa5-v6-drift", "pa6-v6-drift-extra",
          "pb1-v6-headline", "pb2-v6-ablations", "pb3-v6-tsweep", "pb4-v6-sensitivity", "pb5-v6-drift", "pb6-v6-drift-extra")


def arms(run, cell, budget):
    return {name: lib.parse(common.run_command(sets)) for name, sets in run.jobs("laion", cell, budget, 8)}


@pytest.fixture
def setup(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "cell_search_list", lambda cell: 512)


def test_rule_and_labels(setup):
    for rnd in ROUNDS:
        run = lib.load_jobs(rnd)
        for cell, budget in run.cells("laion"):
            for name, a in arms(run, cell, budget).items():
                if name.endswith("_exact_s0"):
                    assert (a.R, a.max_ball_k) == (100, 50)
                    continue
                assert a.abstain_restart, name
                assert a.backend_file.endswith("rc-diffusiondb-r250/diskann.npz"), name
                assert (a.R, a.max_ball_k) == ((250, 10) if name.endswith("_ballk_s0") else (250, 200)), name


def test_headline_three_seeds_at_every_budget(setup):
    run = lib.load_jobs("pa1-v6-headline")
    got = [len(run.jobs("laion", c, b, 8)) for c, b in run.cells("laion")]
    assert got == [3, 3, 3, 3]
    assert run.cells("spacev") and True


def test_oracle_has_no_debt_budget(setup):
    run = lib.load_jobs("pa2-v6-ablations")
    got = arms(run, *run.cells("laion")[0])
    assert got["rc-diffusiondb_oracle_s0"].oracle_serve and got["rc-diffusiondb_oracle_s0"].debt_budget == 0


def test_output_folders_are_the_new_round(setup):
    for rnd in ROUNDS:
        run = lib.load_jobs(rnd)
        for cell, budget in run.cells("laion"):
            for name, a in arms(run, cell, budget).items():
                assert f"/{rnd}/laion/{name}" in str(a.out), (rnd, name)


def test_expected_matches_jobs(setup):
    for rnd in ROUNDS:
        run = lib.load_jobs(rnd)
        for cell, budget in run.cells("laion"):
            names = {n for n, _ in run.jobs("laion", cell, budget, 8)}
            want = {e.split("/")[0] for e in run.expected("laion", cell, budget)}
            assert names <= want, (rnd, names - want)
