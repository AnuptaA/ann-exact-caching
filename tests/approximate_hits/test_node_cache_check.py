

def test_loaded_from_memory_deltas():
    from simulations.approximate_hits import node_cache_check as c
    base = 500_000
    assert c.loaded_from_deltas(1000, base, base + 500, base + 1000) == 1000
    assert c.loaded_from_deltas(1000, base, base + 500, base + 1005) == 1000
    assert c.loaded_from_deltas(1000, base, base + 500, base + 700) == 700
    assert c.loaded_from_deltas(1000, base, base + 400, base + 400) == 500
    assert c.loaded_from_deltas(1000, base, base, base) == 0
