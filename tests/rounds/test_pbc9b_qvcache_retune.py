from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUND = Path(__file__).resolve().parents[2] / "scripts" / "rounds" / "pbc9b-qvcache-retune"


@pytest.fixture
def jobs(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    return lib.load_jobs("pbc9b-qvcache-retune")


def test_cells_and_step_order(jobs):
    assert len(jobs.cells("spacev")) == 8 and len(jobs.cells("laion")) == 3 and len(jobs.cells("medrag")) == 3
    steps = jobs.post("spacev", "spacev-aker-0.99", 0.03, 8)
    names = [s[0] for s in steps]
    assert names == ["build_qvcache"] + [f"spacev-aker-0.99_b0.03_{x}" for x in ("cell", "regions", "tune", "refine", "final", "tuned", "timed")]


def test_commands_charge_and_confirm_until_floor(jobs):
    cmds = {s[0].rsplit("_", 1)[-1]: s[1] for s in jobs.post("spacev", "spacev-aker-0.99", 0.03, 8)}
    assert "QV_CHARGE_REGIONS=1" in cmds["tune"] and "QV_CHARGE_REGIONS=1" in cmds["refine"] and "QV_CHARGE_REGIONS=1" in cmds["final"]
    assert "--until-floor" in cmds["final"] and "--tol 0.01" in cmds["final"]
    assert "qv_region_counts.py" in cmds["regions"] and "--timed" in cmds["timed"]
    assert "QV_CHARGE_REGIONS" not in cmds["timed"]


def test_timed_steps_are_timed(jobs):
    steps = jobs.post("laion", "rc-diffusiondb", 0.03, 8)
    assert [common.is_timed_step(s[0]) for s in steps if s[0].endswith("_timed")] == [True]
    assert not any(common.is_timed_step(s[0]) for s in steps if not s[0].endswith("_timed"))


def test_instance_scripts_set_the_tag():
    for f in ROUND.glob("*.sh"):
        assert "RECAL_AKER_TAG=_pbc9b" in f.read_text(), f
