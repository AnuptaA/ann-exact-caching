import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simulations/approximate_hits/aker_real"))
import aker_tune as at  # noqa: E402

ROUND = ROOT / "scripts" / "rounds" / "t12b-spacev-aker003-ext-confirm"


def write_run(folder, series, x, hit, ret):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{series}_{x:g}.json").write_text(json.dumps({"summary": {"hit_rate": hit, "retention_vs_backend": ret}}))


@pytest.fixture
def tuning(tmp_path, monkeypatch):
    monkeypatch.setattr(at, "OUT", tmp_path)
    monkeypatch.setattr(at, "TARGET", 0.89)
    monkeypatch.setattr(at, "DIRSUF", "")
    pre = tmp_path / "cell" / "trace_b0.003_pre"
    write_run(pre, "init_at0.9", 0.1, 0.0090, 0.893)
    write_run(pre, "init_at0.9", 0.2, 0.0080, 0.895)
    write_run(pre, "init_at0.5", 0.3, 0.0070, 0.905)
    write_run(pre, "init_at0.5", 0.4, 0.0060, 0.920)
    write_run(pre, "init_at0.5", 0.5, 0.0095, 0.850)
    write_run(pre, "prox", 0.1, 0.0100, 0.900)
    return tmp_path


def fake_runner(monkeypatch, full_ret):
    calls = []

    def run_jobs(jobs, workers, first_core):
        for prep, b, series, x in jobs:
            calls.append((series, x))
            write_run(at.cell_dir(prep, b), series, x, 0.005, full_ret[(series, x)])

    monkeypatch.setattr(at, "run_jobs", run_jobs)
    return calls


def test_ranked_aker_is_prefix_hit_order_of_runs_meeting_target(tuning):
    assert at.ranked_aker("cell", "0.003") == [("init_at0.9", 0.1), ("init_at0.9", 0.2), ("init_at0.5", 0.3), ("init_at0.5", 0.4)]


def test_confirm_stops_after_the_batch_with_a_pass_and_skips_done_runs(tuning, monkeypatch):
    write_run(at.cell_dir("cell", "0.003"), "init_at0.9", 0.1, 0.009, 0.88)
    calls = fake_runner(monkeypatch, {("init_at0.9", 0.2): 0.87, ("init_at0.5", 0.3): 0.895, ("init_at0.5", 0.4): 0.91})
    at.confirm_until_floor(["cell:0.003"], 2, 0)
    assert calls == [("init_at0.9", 0.2), ("init_at0.5", 0.3), ("init_at0.5", 0.4)]
    out = json.loads((at.cell_dir("cell", "0.003") / "CONFIRM.json").read_text())
    assert (out["ranked"], out["tried"], out["new_runs"], out["remaining"], out["passed"]) == (4, 4, 3, 0, True)
    assert [r["meets"] for r in out["runs"]] == [False, False, True, True]


def test_confirm_runs_out_without_a_pass(tuning, monkeypatch):
    fake_runner(monkeypatch, {k: 0.8 for k in [("init_at0.9", 0.1), ("init_at0.9", 0.2), ("init_at0.5", 0.3), ("init_at0.5", 0.4)]})
    at.confirm_until_floor(["cell:0.003"], 3, 0)
    out = json.loads((at.cell_dir("cell", "0.003") / "CONFIRM.json").read_text())
    assert (out["tried"], out["remaining"], out["passed"]) == (4, 0, False)


def test_max_new_caps_the_new_runs(tuning, monkeypatch):
    calls = fake_runner(monkeypatch, {k: 0.8 for k in [("init_at0.9", 0.1), ("init_at0.9", 0.2), ("init_at0.5", 0.3), ("init_at0.5", 0.4)]})
    at.confirm_until_floor(["cell:0.003"], 8, 0, max_new=2)
    assert len(calls) == 2
    out = json.loads((at.cell_dir("cell", "0.003") / "CONFIRM.json").read_text())
    assert (out["new_runs"], out["tried"], out["remaining"]) == (2, 2, 2)


def load_run_cell():
    spec = importlib.util.spec_from_file_location("t12_run_cell", ROUND / "run_cell.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_round_has_one_step_and_a_confirm_command_for_aker_only():
    pytest.importorskip("simulations.approximate_hits.online_sim")
    rc = load_run_cell()
    cmd = rc.confirm_command("spacev-aker-0.6", 0.003, "0.0012302", "2")
    assert "--confirm-until-floor" in cmd and "--target 0.89" in cmd and "AKER_POOL_FRAC=0.0012302" in cmd
    assert cmd.endswith("--max-new 2") and "--max-new" not in rc.confirm_command("c", 0.003, "0.1", "")
    assert ":0.003 " in cmd
    assert "--target 0.87 " in rc.confirm_command("c", 0.003, "0.1", "", "0.87")


def test_t12d_wrapper_runs_the_t12b_script_under_its_own_run_name():
    pytest.importorskip("simulations.approximate_hits.online_sim")
    import phase234lib as lib

    mod = lib.load_jobs("t12d-spacev-aker003-ext-confirm")
    steps = mod.post("spacev", "spacev-aker-0.6", 0.003, 1)
    name, cmd, marker, _ = steps[0]
    assert "t12d-spacev-aker003-ext-confirm" in marker and "t12b-spacev-aker003-ext-confirm/run_cell.py" in cmd
    assert "--target" not in cmd
