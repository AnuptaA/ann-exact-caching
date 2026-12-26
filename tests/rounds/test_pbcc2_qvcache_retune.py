from pathlib import Path

import pytest

pytest.importorskip("simulations.approximate_hits.online_sim")

import phase234lib as lib

common = lib.common
ROUND = Path(__file__).resolve().parents[2] / "scripts" / "rounds" / "pbcc2-qvcache-retune"
CHANGED = ROUND / "changed_timed.py"


@pytest.fixture
def jobs(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    return lib.load_jobs("pbcc2-qvcache-retune")


def test_cells(jobs):
    assert len(jobs.cells("spacev")) == 6
    assert jobs.cells("laion") == [("rc-diffusiondb", 0.01), ("rc-diffusiondb", 0.03)]
    assert jobs.cells("medrag") == [("medrag-ip-100k", 0.001), ("medrag-ip-100k", 0.003), ("medrag-ip-100k", 0.0003)]
    assert jobs.cells("triviaqa") == [("triviaqa-ip-0.99", 0.003)]


def test_retune_steps_charge_and_floor_rule(jobs):
    cmds = {s[0].rsplit("_", 1)[-1]: s[1] for s in jobs.post("spacev", "spacev-aker-0.99", 0.03, 8)}
    for step in ("tune", "refine", "final"):
        assert "QV_CHARGE_REGIONS=1" in cmds[step]
    assert "--until-floor" in cmds["final"] and "--tol 0.01" in cmds["final"]
    assert "qv_region_counts.py" in cmds["regions"] and "changed_timed.py" in cmds["timed"]
    plain = {s[0].rsplit("_", 1)[-1]: s[1] for s in jobs.post("spacev", "spacev-aker-0.6", 0.01, 8)}
    assert "--until-floor" not in plain["final"]


def test_retune_outputs_are_tagged_and_old_final_is_not(jobs, monkeypatch):
    monkeypatch.setenv("RECAL_AKER_TAG", "_pbcc2")
    timed = dict((s[0], s[1]) for s in jobs.post("spacev", "spacev-aker-0.6", 0.01, 8))["spacev-aker-0.6_b0.01_timed"]
    old = timed.split("--old ")[1].split()[0]
    new = timed.split("--new ")[1].split()[0]
    assert "_pbcc2" in new and "_pbcc2" not in old


def test_extended_steps_read_the_old_folder(jobs, monkeypatch):
    monkeypatch.setenv("RECAL_AKER_TAG", "_pbcc2")
    steps = jobs.post("laion", "rc-diffusiondb", 0.03, 8)
    names = [s[0] for s in steps]
    assert names == ["rc-diffusiondb_b0.03_extlist", "rc-diffusiondb_b0.03_extconfirm", "rc-diffusiondb_b0.03_ext_timed"]
    assert all("_pbcc2" not in s[1] for s in steps[:2])
    assert "--out-suffix _ext" in steps[1][1] and "--until-floor" in steps[1][1]
    assert common.is_timed_step(names[2]) and not common.is_timed_step(names[0]) and not common.is_timed_step(names[1])


def test_extended_dry_run_only_lists(jobs, monkeypatch):
    monkeypatch.setattr(common, "DRY", True)
    assert [s[0] for s in jobs.post("laion", "rc-diffusiondb", 0.03, 8)] == ["rc-diffusiondb_b0.03_extlist"]


def test_changed_timed_decision(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("changed_timed", CHANGED)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    new = dict(setting="a", hit_mean=0.5, retention_mean=0.9)
    assert mod.changed(None, new)
    assert not mod.changed(dict(new), new)
    assert mod.changed(dict(new, hit_mean=0.4), new)


def test_instance_scripts_set_the_tag():
    for f in ROUND.glob("*.sh"):
        assert "RECAL_AKER_TAG=_pbcc2" in f.read_text(), f


def test_pbcd2_wrapper_uses_its_own_round_name(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    old = lib.load_jobs("pbcc2-qvcache-retune")
    new = lib.load_jobs("pbcd2-qvcache-retune")
    assert new.cells("spacev") == old.cells("spacev")
    assert new.base.RUN == "pbcd2-qvcache-retune"
    assert new.base.HERE == old.HERE


def test_pbcd2_confirms_until_floor_on_every_retuned_cell(monkeypatch):
    monkeypatch.setattr(common, "DRY", False)
    old = lib.load_jobs("pbcc2-qvcache-retune")
    new = lib.load_jobs("pbcd2-qvcache-retune")
    plain = next(c for c in old.cells("spacev") if c not in old.UNTIL_FLOOR)
    final = lambda m, c: next(s[1] for s in m.post("spacev", *c, 1) if s[0].endswith("_final"))
    assert "--until-floor" not in final(old, plain)
    assert "--until-floor" in final(new, plain)
