

def points(nodes, per_node_kb, loaded, constant=300_000):
    """Memory of fresh processes at nodes // 8 .. nodes when at most `loaded` nodes can be cached."""
    return [(n, constant + per_node_kb * min(n, loaded)) for n in (nodes // 8, nodes // 4, nodes // 2, nodes)]


def test_loaded_from_memory_points():
    from simulations.approximate_hits import node_cache_check as c
    assert c.loaded_from_deltas(80_000, points(80_000, 0.4, 80_000))[0] == 80_000
    assert c.loaded_from_deltas(80_000, points(80_000, 0.4, 79_500))[0] == 80_000
    assert abs(c.loaded_from_deltas(80_000, points(80_000, 0.4, 60_000))[0] - 60_000) <= 1
    assert abs(c.loaded_from_deltas(80_000, points(80_000, 0.4, 45_000))[0] - 45_000) <= 1


def test_shortfall_above_the_tolerance_is_reported_not_clamped():
    from simulations.approximate_hits import node_cache_check as c
    loaded, estimate = c.loaded_from_deltas(80_000, points(80_000, 0.4, 79_000))
    assert loaded < 80_000
    assert abs(estimate - 79_000) <= 1


def test_constant_memory_does_not_hide_a_short_load():
    from simulations.approximate_hits import node_cache_check as c
    big = 400_000
    assert c.loaded_from_deltas(80_000, points(80_000, 0.4, 50_000, big))[0] < 80_000 * 0.95


def test_memory_that_does_not_grow_is_refused():
    import pytest
    from simulations.approximate_hits import node_cache_check as c
    with pytest.raises(SystemExit):
        c.loaded_from_deltas(80_000, points(80_000, 0.4, 5_000))


def test_rss_child_reports_delta_for_zero_nodes(monkeypatch, capsys):
    from simulations.approximate_hits import node_cache_check as c
    sizes = iter([100, 160])
    monkeypatch.setattr(c, "rss_kb", lambda: next(sizes))
    monkeypatch.setattr(c, "open_captured", lambda *args: ("", object()))
    monkeypatch.setattr(c.sys, "argv", ["x", "--index-dir", "d", "--nodes", "0", "--rss-child"])
    assert c.main() == 0
    assert '"delta_kb": 60' in capsys.readouterr().out


def test_index_stays_open_while_memory_is_read(monkeypatch, capsys):
    from simulations.approximate_hits import node_cache_check as c
    state = {"freed": False}

    class Index:
        def __del__(self):
            state["freed"] = True

    seen = []

    def fake_rss():
        seen.append(state["freed"])
        return 100

    monkeypatch.setattr(c, "rss_kb", fake_rss)
    monkeypatch.setattr(c, "open_captured", lambda *args: ("", Index()))
    c.rss_child("d", 10, 1)
    assert seen == [False, False]
