import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common

TUNED_L = {"rc-diffusiondb": 512, "triviaqa-ip-0.6": 1250, "triviaqa-ip-0.99": 1250, "medrag-ip-100k": 128}
FINAL_RC = {"laion": (250, 200), "triviaqa": (250, 200), "medrag": (128, 100)}


@pytest.fixture
def run(monkeypatch, tmp_path):
    for name in ("base_sets", "run_command"):
        monkeypatch.setattr(common, name, getattr(common, name))
    monkeypatch.setattr(common, "cell_search_list", TUNED_L.get)
    lib.tuned_repo(tmp_path, monkeypatch)
    return lib.load_jobs("pbc1-v13-exact-backend")


def parsed(sets):
    return lib.parse(common.run_command(sets))


def test_exact_arm_is_the_final_job_without_the_backend(run):
    for dataset in ("laion", "triviaqa", "medrag"):
        for cell, budget in run.cells(dataset):
            final = dict(run.load(run.SOURCE[cell][0]).jobs(dataset, cell, budget, 8))
            (name, sets), = run.jobs(dataset, cell, budget, 8)
            ref = final[f"{cell}_b{budget:g}_s0"]
            keep = [s for s in ref if not s.startswith(("backend_file=", "backend_target=", "out="))]
            assert [s for s in sets if not s.startswith("out=")] == keep
            exact, base = parsed(sets), parsed(ref)
            assert exact.backend_file is None
            assert not any(x.startswith(("backend_file=", "backend_target=")) for x in sets)
            assert base.backend_file is not None
            assert (exact.R, exact.max_ball_k) == (base.R, base.max_ball_k) == FINAL_RC[dataset]
            assert exact.seed == 0 and exact.budget == budget < 1
            assert name == f"{cell}_b{budget:g}_exact_s0"


def test_cells_and_output_paths(run):
    assert [c for d in ("laion", "triviaqa", "medrag", "spacev") for c, _ in run.cells(d)] == [
        "rc-diffusiondb", "triviaqa-ip-0.6", "triviaqa-ip-0.99", "medrag-ip-100k"]
    (name, sets), = run.jobs("medrag", "medrag-ip-100k", 0.001, 8)
    assert f"out={common.RUNS / run.RUN / 'medrag' / name}" in sets
    assert "pbc1-v13-exact-backend" > "pba2-v13-captune-40k"
