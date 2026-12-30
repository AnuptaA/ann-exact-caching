"""--abstain-restart: off by default and bitwise identical when off; the restart rule."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.append(str(Path(__file__).parent))

import numpy as np
import pytest

pytest.importorskip("simulations.approximate_hits.cachecore")

import fixture_v9 as fx
from simulations.approximate_hits import online_sim as osim


def stub(lam=None, debt=30.0, cal_ends=(10, 20, 30), refit="none"):
    sim = object.__new__(osim.Sim)
    sim.a = SimpleNamespace(debt_budget=60.0, debt_auto=False, debt_max_aim=0.99, target=0.9, batch=1000)
    sim.T = 0.9
    sim.lam = lam
    sim.debt = debt
    sim.debt_B = 12.0
    sim.cal = [(t, None, None, None, None) for t in cal_ends]
    sim.events = []
    sim.refit_mode = refit
    sim._refit_pending = False
    return sim


def test_default_is_off():
    assert osim.make_parser().parse_args(["--preset", "v9"]).abstain_restart is False
    assert osim.make_parser().parse_args(["--abstain-restart"]).abstain_restart is True


def test_off_is_bitwise_identical():
    _, base = fx.run_sim("core_static", ["--debt-budget", "60"])
    _, off = fx.run_sim("core_static", ["--debt-budget", "60", "--no-abstain-restart"])
    assert fx.summary(base) == fx.summary(off)
    assert not any(e["event"] == "abstain_restart" for e in base["events"])
    assert not any("abstain_restart" in b for b in base["log"])


def test_on_without_a_lockout_changes_nothing():
    _, base = fx.run_sim("core_static", ["--debt-budget", "60"])
    _, on = fx.run_sim("core_static", ["--debt-budget", "60", "--abstain-restart"])
    assert fx.summary(base) == fx.summary(on)


def test_restart_zeroes_the_debt_when_the_whole_window_was_abstaining():
    sim = stub()
    assert sim.abstain_restart(10, True) is True        # the streak starts at 10, the window holds 10, 20, 30
    assert sim.debt == 0.0 and sim.debt_B is None
    assert sim.events[-1]["event"] == "abstain_restart" and sim.events[-1]["debt"] == 30.0


def test_no_restart_while_the_window_holds_labels_from_before_the_streak():
    sim = stub(cal_ends=(5, 10, 20, 30))
    sim.abstain_restart(10, True)
    assert sim.abstain_restart(30, True) is False
    assert sim.debt == 30.0 and not sim.events


def test_no_restart_when_a_batch_served_or_the_cutoff_is_defined_or_no_debt():
    sim = stub(cal_ends=(5,))
    sim.abstain_restart(10, True)
    assert sim.abstain_restart(20, False) is False      # a serving batch ends the streak
    assert sim._abstain_first is None
    assert stub(lam=1.0).abstain_restart(30, True) is False
    assert stub(debt=0.0).abstain_restart(30, True) is False


def test_hitless_queries_that_cover_the_debt_leave_no_pause():
    sim = stub()                        # debt 30 at T 0.9 needs 300 queries
    sim._misses_since_audit = 400
    assert sim.abstain_restart(10, True) is True
    assert getattr(sim, "hold_until", 0) == 0 and "pause_until" not in sim.events[-1]


def test_only_the_rest_of_the_debt_is_paused():
    sim = stub()
    sim._misses_since_audit = 120       # 180 of the 300 queries are still owed: one batch from t = 10
    assert sim.abstain_restart(10, True) is True
    assert sim.hold_until == 1010 and sim.events[-1]["pause_until"] == 1010
    sim = stub()
    sim._misses_since_audit = 0         # 300 owed, still inside one batch
    sim.abstain_restart(10, True)
    assert sim.hold_until == 1010
    sim = stub(debt=300.0)
    sim.abstain_restart(10, True)       # 3000 owed: three batches
    assert sim.hold_until == 3010


def test_restart_marks_a_refit_after_stop():
    sim = stub(cal_ends=(30,), refit="after-stop")
    assert sim.abstain_restart(30, True) is True
    assert sim._refit_pending is True


def test_forced_lockout_restarts_once_the_window_is_all_abstaining(monkeypatch):
    orig = osim.Sim.calibrate

    def locked(self, t):
        orig(self, t)
        if t > 2400 and not getattr(self, "_unlocked", False):
            self.lam = None
            self.debt = max(self.debt, 5.0)

    monkeypatch.setattr(osim.Sim, "calibrate", locked)
    _, res = fx.run_sim("core_static", ["--debt-budget", "60", "--abstain-restart", "--cal-span", "600"])
    ev = [e for e in res["events"] if e["event"] == "abstain_restart"]
    assert ev and ev[0]["debt"] >= 5.0
    assert any(b.get("abstain_restart") for b in res["log"])


def test_fingerprint_is_logging_only():
    _, base = fx.run_sim("core_static", ["--debt-budget", "60"])
    _, fp = fx.run_sim("core_static", ["--debt-budget", "60", "--fingerprint"])
    assert all(set(b["fp"]) == {"score", "feat", "near", "model", "entries"} for b in fp["log"])
    assert fx.summary(base) == fx.summary(fp)
    assert not any("fp" in b for b in base["log"])


def test_core_seq_build_is_off_by_default_and_on_in_final_v6(monkeypatch):
    from simulations.approximate_hits import presets
    assert osim.make_parser().parse_args(["--preset", "v9"]).core_seq_build is False
    assert "core_seq_build" not in presets.PRESETS["final"]
    assert presets.PRESETS["final-v6"]["core_seq_build"] is True
    monkeypatch.delenv("CORE_SEQ_BUILD", raising=False)
    fx.run_sim("core_static", ["--core-seq-build"])
    import os
    assert os.environ["CORE_SEQ_BUILD"] == "1"
    monkeypatch.delenv("CORE_SEQ_BUILD")
