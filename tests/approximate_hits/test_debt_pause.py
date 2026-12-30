"""Debt stop: the pause lasts at least today's length and until the paused queries make up the debt."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.append(str(Path(__file__).parent))

import pytest

pytest.importorskip("simulations.approximate_hits.cachecore")

from simulations.approximate_hits import online_sim as osim


def stub(T=0.9, batch=1000):
    sim = object.__new__(osim.Sim)
    sim.a = SimpleNamespace(batch=batch, debt_budget=60.0, debt_auto=False, debt_max_aim=0.99, target=T)
    sim.T = T
    sim.debt = 0.0
    sim.cal, sim.ref, sim.audits = [], [], []
    sim.refit_mode = "none"
    return sim


def test_today_is_the_rest_of_the_batch_and_one_batch():
    # stop at 4200 in the batch ending at 5000: 799 + 1000 queries, serving again from 6000
    assert stub().debt_pause_end(5000, 56.0, 4200) == 6000
    assert stub().debt_pause_end(5000, 56.0, None) == 6000


def test_debt_larger_than_today_extends_to_a_batch_end():
    # 300 / 0.1 = 3000 queries after position 4200 end at 7201, so the pause runs to the end of that batch
    assert stub().debt_pause_end(5000, 300.0, 4200) == 8000


def test_debt_smaller_than_today_changes_nothing():
    assert stub().debt_pause_end(5000, 56.0, 4200) == 6000
    assert stub().debt_pause_end(5000, 179.9, 4200) == 6000


def test_target_095():
    # 100 / 0.05 = 2000 queries after 4200 end at 6201, rounded up to 7000
    assert stub(T=0.95).debt_pause_end(5000, 100.0, 4200) == 7000
    # exactly at today's end: unchanged
    assert stub(T=0.95).debt_pause_end(5000, 79.95, 4200) == 6000


def test_debt_stop_sets_the_hold_and_resets_the_debt():
    sim = stub()
    sim.debt = 55.0
    sim.debt_stop(5000, 300.0, 4200)
    assert sim.hold_until == 8000 and sim._owed_hold == 8000 and sim.debt == 0.0
    sim.debt_stop(9000, 56.0, 8200)
    assert sim.hold_until == 10000 and sim._owed_hold == 0


def alarm_stub(owed):
    sim = stub()
    sim.a = SimpleNamespace(batch=1000, drift_queries=2000, alarm_mode="hold", og_every=0)
    sim.n_checks = 0
    sim._owed_hold = owed
    return sim


def test_alarm_hold_does_not_cut_a_debt_pause_short():
    sim = alarm_stub(8000)
    sim._og_alarm(6000)
    assert sim.hold_until == 8000
    sim = alarm_stub(0)
    sim._og_alarm(6000)
    assert sim.hold_until == 7000
