import numpy as np

from simulations.approximate_hits import label_check as lc


def test_brute_force_matches_a_full_sort():
    rng = np.random.default_rng(0)
    db = rng.integers(-5, 6, size=(1200, 8)).astype(np.float32)
    q = rng.integers(-5, 6, size=(7, 8)).astype(np.float64)
    lc.BLOCK = 300
    ids, dist = lc.brute_force(q, db, 1000)
    for r in range(len(q)):
        d = ((db[:1000].astype(np.float64) - q[r]) ** 2).sum(1)
        want = np.lexsort((np.arange(1000), d))[:lc.K]
        assert ids[r].tolist() == want.tolist()
        assert np.array_equal(dist[r], d[want])


def test_exact_dist_keeps_the_row_order():
    rng = np.random.default_rng(1)
    db = rng.integers(-5, 6, size=(50, 4)).astype(np.float32)
    q = rng.integers(-5, 6, size=(2, 4)).astype(np.float64)
    ids = np.array([[7, 3, 40], [1, 0, 9]])
    out = lc.exact_dist(q, db, ids)
    for r in range(2):
        for j, i in enumerate(ids[r]):
            assert out[r, j] == ((db[i].astype(np.float64) - q[r]) ** 2).sum()
