import pytest

from simulations.approximate_hits import miss_fetch as mf


def test_mode_follows_the_deep_query_cost():
    assert mf.mode(normal_ms=118, deep_ms=112) == "sync"
    assert mf.mode(normal_ms=100, deep_ms=100) == "sync"
    assert mf.mode(normal_ms=83, deep_ms=89) == "background"


def test_composed_time_and_backend_work():
    assert mf.composed_ms(0.5, 2.0, 100, 150, "background") == pytest.approx(52.0)
    assert mf.composed_ms(0.5, 2.0, 100, 150, "sync") == pytest.approx(77.0)
    assert mf.composed_ms(0.5, 2.0, 100, 150) == pytest.approx(52.0)
    assert mf.backend_work(0.5, 20, 100, "sync") == pytest.approx(50.0)
    assert mf.backend_work(0.5, 20, 100, "background") == pytest.approx(60.0)
