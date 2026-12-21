

def test_loaded_from_memory_deltas():
    from simulations.approximate_hits import node_cache_check as c
    base = 500_000
    assert c.loaded_from_deltas(1000, base, base + 500, base + 1000) == 1000
    assert c.loaded_from_deltas(1000, base, base + 500, base + 1005) == 1000
    assert c.loaded_from_deltas(1000, base, base + 500, base + 700) == 700
    assert c.loaded_from_deltas(1000, base, base + 400, base + 400) == 500
    assert c.loaded_from_deltas(1000, base, base, base) == 0


def test_rss_child_reports_delta_for_zero_nodes(monkeypatch, capsys):
    from simulations.approximate_hits import node_cache_check as c
    sizes = iter([100, 160])
    monkeypatch.setattr(c, "rss_kb", lambda: next(sizes))
    monkeypatch.setattr(c, "open_captured", lambda *args: "")
    monkeypatch.setattr(c.sys, "argv", ["x", "--index-dir", "d", "--nodes", "0", "--rss-child"])
    assert c.main() == 0
    assert '"delta_kb": 60' in capsys.readouterr().out
