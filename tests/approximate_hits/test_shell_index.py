import numpy as np
import pytest

pytest.importorskip("simulations.approximate_hits.cachecore")

import fixture_v9 as fx
from simulations.approximate_hits import lance_pq, shell_index


def run_with_pq(variant, tmp_path, scope="all", extra=()):
    D, _ = fx.world(update=variant == "core_update")
    dim = D["db"].shape[1]
    lance_pq.build(D["db"], nsv=dim // 4, padded=dim, out=tmp_path, train_n=2000)
    args = ["--core-shell-code", "pq", "--core-pq-dir", str(tmp_path), "--memory-accounting", "bytes", "--pool-dtype", "native",
            "--f", "0.99", "--shell-scope", scope] + list(extra)
    return fx.run_sim(variant, args)


def counts(cache, scope, qidx):
    cache.shell_scope = scope
    X, near = cache.features(qidx)
    return X, near


def assert_same_count(cache):
    qidx = np.arange(fx.N_Q)
    Xa, na = counts(cache, "all", qidx)
    cache.core.reset_shell_index_stats()
    Xi, ni = counts(cache, "indexed", qidx)
    stats = cache.core.shell_index_stats()
    assert np.array_equal(Xa, Xi) and np.array_equal(na, ni)
    assert stats["lookups"] == len(qidx) and stats["stale_lookups"] == 0
    return stats


def test_indexed_count_equals_all_static(tmp_path):
    sim, _ = run_with_pq("core_static", tmp_path)
    stats = assert_same_count(sim.cache)
    assert stats["cells"] > 1 and stats["samples_scanned"] > 0


def test_indexed_count_equals_all_after_updates_and_removals(tmp_path):
    sim, _ = run_with_pq("core_update", tmp_path)
    cache = sim.cache
    assert_same_count(cache)
    builds = cache.index_builds
    cache.remove(next(iter(cache.entries)))
    assert not cache.core.shell_index_valid()
    assert_same_count(cache)
    assert cache.index_builds == builds + 1


def test_indexed_run_charges_the_index_and_logs_rebuilds(tmp_path):
    sim, res = run_with_pq("core_static", tmp_path, scope="indexed", extra=["--budget", "0.3"])
    last = res["log"][-1]
    assert last["charged_bytes"]["shell_index"] > 0 and sim.cache.index_builds > 0
    assert last["shell_index"]["builds"] == sim.cache.index_builds and last["shell_index"]["build_s"] > 0
    assert last["shell_index"]["stale_lookups"] == 0
    assert last["shell_index"]["samples"] > 0
    assert 0 < last["shell_index"]["scan_share"] <= 1


def test_kmeans_cells_cover_all_points():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 8)).astype(np.float32)
    cent, assign = shell_index.kmeans(x, shell_index.n_cells(len(x)))
    assert len(cent) == 23 and len(assign) == 500 and assign.max() < 23


def test_scan_fraction_counts_a_fixed_subset(tmp_path):
    sim, _ = run_with_pq("core_static", tmp_path)
    cache = sim.cache
    cache.shell_scope = "all"
    qidx = np.arange(fx.N_Q)
    full, _ = cache.features(qidx)
    cache.shell_scan_frac = 0.5
    half, _ = cache.features(qidx)
    again, _ = cache.features(qidx)
    assert np.array_equal(half, again)
    assert np.array_equal(full[:, :-1], half[:, :-1]) and not np.array_equal(full[:, -1], half[:, -1])
    assert abs(full[:, -1].mean() - half[:, -1].mean()) < 0.5
    cache.shell_scan_frac = 1.0
    back, _ = cache.features(qidx)
    assert np.array_equal(full, back)
