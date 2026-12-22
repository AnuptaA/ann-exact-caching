import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common


def test_k_settings_follow_the_series_rule():
    run = lib.load_jobs("p09-vark")
    assert run.k_sets(1, "spacev-aker-0.99") == ["k=1", "ball_k_series=True", "og_admit_all=2", "R=100", "max_ball_k=50",
                                                  "core_ef2=2048"]
    assert run.k_sets(5, "medrag-ip-100k")[3:5] == ["R=100", "max_ball_k=50"]
    assert run.k_sets(100, "triviaqa-ip-0.6") == ["k=100", "ball_k_series=True", "og_admit_all=200", "R=500",
                                                   "max_ball_k=500", "core_ef2=2048"]


@pytest.mark.real_tuning
def test_vark_commands_parse_and_k100_uses_its_labels(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    run = lib.load_jobs("p09-vark")
    assert run.cells("laion") == []
    for dataset in ("spacev", "triviaqa", "medrag"):
        (cell, budget), = run.cells(dataset)
        jobs = run.jobs(dataset, cell, budget, 8)
        assert len(jobs) == 3
        for name, sets in jobs:
            a = lib.parse(common.run_command(sets))
            k = int(name.split("_k")[1].split("_")[0])
            assert a.k == k and a.ball_k_series
            assert ("-k100/diskann.npz" in a.backend_file) == (k == 100)
            assert a.core_ef1 == 16
        assert len(run.expected(dataset, cell, budget)) == 3 * 4


@pytest.mark.real_tuning
def test_k100_needs_its_tuned_ef1(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch, extra_variants=())
    run = lib.load_jobs("p09-vark")
    with pytest.raises(SystemExit):
        run.jobs("medrag", "medrag-ip-100k", 0.001, 8)


def test_k100prep_steps(monkeypatch, tmp_path):
    lib.tuned_repo(tmp_path, monkeypatch)
    prep = lib.load_jobs("p08-k100prep")
    (cell, budget), = prep.cells("triviaqa")
    backend, state, tune = prep.post("triviaqa", cell, budget, 16)
    assert "k_backend.py --workload triviaqa-ip-0.6 --k 100" in backend[1] and backend[2].endswith("-k100/diskann.npz")
    assert "--save-state" in state[1] and "--k 100" in state[1] and "--max-queries 21000" in state[1]
    assert "--workload triviaqa-ip-0.6@k100" in tune[1] and tune[2].endswith("_k100.json") and tune[3] == [tune[2]]
    assert len(prep.expected("triviaqa", cell, budget)) == 5
    assert prep.jobs("triviaqa", cell, budget, 8) == []
