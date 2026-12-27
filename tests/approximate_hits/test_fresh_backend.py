import numpy as np
import pytest

from simulations.approximate_hits import fresh_backend as fb
from simulations.approximate_hits.backend_states import RequestLabels


class Ev(fb.Events):
    def __init__(self, initial, times, ids, insert):
        self.initial = initial
        order = np.argsort(times, kind="stable")
        self.t, self.id, self.insert = times[order], ids[order], insert[order]
        self.next = 0


def make(n=400, ni=100, nd=150, d=8, seed=0, at=50):
    rng = np.random.default_rng(seed)
    table = rng.normal(size=(n + ni, d)).astype(np.float32)
    initial = np.zeros(n + ni, bool)
    initial[:n] = True
    dele = rng.choice(n, nd, replace=False)
    ids = np.r_[np.arange(n, n + ni), dele]
    ins = np.r_[np.ones(ni, bool), np.zeros(nd, bool)]
    ev = Ev(initial, np.full(len(ids), at), ids, ins)
    return table, initial, dele, ev


def run(table, initial, ev, q, stream, widths=(10, 30)):
    static = fb.BruteIndex(table, np.flatnonzero(initial))
    dyn = fb.BruteIndex(table, [])
    return fb.label_stream(stream, q, ev, static, dyn, widths, 16)


def test_matches_exact_and_never_returns_deleted():
    table, initial, dele, ev = make()
    q = np.random.default_rng(1).normal(size=(60, 8)).astype(np.float32)
    ans, deep, stats = run(table, initial, ev, q, np.arange(60))
    live = initial.copy()
    live[dele] = False
    live[400:] = True
    exact = fb.BruteIndex(table, np.flatnonzero(live)).search(q, 30)[0]
    assert np.array_equal(ans[50:], exact[50:, :10])
    assert np.array_equal(deep[50:], exact[50:])
    assert not np.isin(ans[50:], dele).any()
    assert (ans[:50] < 400).all()
    assert stats["inserts"] == 100 and stats["deletes"] == 150


def test_inserted_point_is_returned_when_nearest():
    table, initial, dele, ev = make()
    q = table[[420]].copy()
    ans, _, _ = run(table, initial, ev, q, np.array([0, 0, 0] + [0] * 60))
    assert ans[0, 0] != 420
    assert ans[-1, 0] == 420


def test_short_static_list_is_searched_again():
    table, initial, dele, ev = make(nd=0)
    q = np.random.default_rng(2).normal(size=(1, 8)).astype(np.float32)
    top = fb.BruteIndex(table, np.flatnonzero(initial)).search(q, 60)[0][0]
    ev.id = np.r_[ev.id, top[:30]]
    ev.t = np.r_[ev.t, np.full(30, 50)]
    ev.insert = np.r_[ev.insert, np.zeros(30, bool)]
    ans, deep, stats = run(table, initial, ev, q, np.array([0] * 60))
    assert stats["static_researched"] > 0
    assert (ans[-1] >= 0).all() and (deep[-1] >= 0).all()
    assert not np.isin(deep[-1], top[:30]).any()


def test_recall_series_is_one_for_exact_backend():
    table, initial, dele, ev = make()
    q = np.random.default_rng(3).normal(size=(60, 8)).astype(np.float32)
    rank = fb.BruteIndex(table, np.arange(len(table))).search(q, 200)[0].astype(np.int32)
    static = fb.BruteIndex(table, np.flatnonzero(initial))
    dyn = fb.BruteIndex(table, [])
    _, _, stats = fb.label_stream(np.arange(60), q, ev, static, dyn, (10, 30), 16, rank=rank, recall_every=10)
    assert sorted(stats["recall_series"]) == [0, 10, 20, 30, 40, 50]
    assert min(stats["recall_series"].values()) == 1.0


def test_merge_dedups_and_drops_deleted():
    deleted = np.zeros(10, bool)
    deleted[3] = True
    out = fb.merge(np.array([1, 3, 2]), np.array([1.0, 0.5, 2.0]), np.array([2, 4, -1]), np.array([2.0, 3.0, 0.0]), deleted, 5)
    assert out.tolist() == [1, 2, 4, -1, -1]


def test_request_labels_rows(tmp_path):
    ids = np.array([5, 7, 5, 9])
    np.save(tmp_path / "ids.npy", ids)
    np.save(tmp_path / "answer.npy", np.arange(8, dtype=np.int32).reshape(4, 2))
    np.save(tmp_path / "deep.npy", np.arange(12, dtype=np.int32).reshape(4, 3))
    (tmp_path / "labels.json").write_text('{"n": 4}')
    lab = RequestLabels(tmp_path)
    lab.check_stream(ids)
    lab.check_stream(ids[:2])
    with pytest.raises(SystemExit):
        lab.check_stream(ids[::-1])
    ans, deep = lab.initial_rows(10)
    assert ans[5].tolist() == [0, 1] and ans[8].tolist() == [-1, -1]
    lab.refresh(ans, deep, 2, 3)
    assert ans[5].tolist() == [4, 5] and deep[5].tolist() == [6, 7, 8]
    lab.refresh(ans, None, 3, 99)
    assert ans[9].tolist() == [6, 7]


def test_distance_check_catches_an_approximate_source():
    table, initial, dele, ev = make()
    q = np.random.default_rng(4).normal(size=(5, 8)).astype(np.float32)

    class Rough(fb.BruteIndex):
        def search(self, queries, k, L=None):
            i, d = super().search(queries, k, L)
            return i, d * 1.5

    static, dyn = Rough(table, np.flatnonzero(initial)), fb.BruteIndex(table, [])
    with pytest.raises(SystemExit):
        fb.label_stream(np.arange(5), q, ev, static, dyn, (10, 30), 16, table=table)
    ans, deep, _ = fb.label_stream(np.arange(5), q, make()[3], static, dyn, (10, 30), 16, table=table, recompute=True)
    assert (ans >= 0).all()


def test_labels_follow_the_batch_start_state():
    table, initial, dele, ev = make(at=55)
    q = np.random.default_rng(5).normal(size=(10, 8)).astype(np.float32)
    stream = np.array([0] * 100 + [1] * 100)
    kw = dict(sim_batch=20, warmup=10)
    static, dyn = fb.BruteIndex(table, np.flatnonzero(initial)), fb.BruteIndex(table, [])
    ans, _, _ = fb.label_stream(stream, q, ev, static, dyn, (10, 30), 16, **kw)
    # events at 55 apply at the batch start 70: requests 50..69 still see the initial database
    assert (ans[:70] < 400).all() and np.array_equal(ans[:70], np.tile(ans[0], (70, 1)))
    assert np.array_equal(ans[70:100], np.tile(ans[70], (30, 1)))
    assert not np.array_equal(ans[0], ans[70])
    assert not np.isin(ans[70:], dele).any()


def test_per_request_mode_sees_the_change_at_its_request():
    table, initial, dele, ev = make(at=50)
    q = np.random.default_rng(5).normal(size=(10, 8)).astype(np.float32)
    static, dyn = fb.BruteIndex(table, np.flatnonzero(initial)), fb.BruteIndex(table, [])
    ans, _, _ = fb.label_stream(np.array([0] * 100), q, ev, static, dyn, (10, 30), 16, sim_batch=1)
    assert np.array_equal(ans[:50], np.tile(ans[0], (50, 1))) and not np.array_equal(ans[49], ans[50])


def test_recheck_matches_the_series_and_sees_a_wrong_answer():
    from simulations.approximate_hits.recall_recheck import recheck
    table, initial, dele, ev = make()
    q = np.random.default_rng(1).normal(size=(60, 8)).astype(np.float32)
    stream = np.arange(60)
    rank = np.argsort(((q[:, None] - table[None]) ** 2).sum(-1), axis=1).astype(np.int32)
    static = fb.BruteIndex(table, np.flatnonzero(initial))
    dyn = fb.BruteIndex(table, [])
    ans, _, stats = fb.label_stream(stream, q, ev, static, dyn, (10, 30), 16, rank=rank, recall_every=10)
    ev.next = 0
    res = recheck(stream, rank, ev, ans, block=20, every=10)
    assert res["mean"] == 1.0 and all(v == 1.0 for v in res["points"].values())
    assert res["points"].keys() == stats["recall_series"].keys()
    bad = ans.copy()
    bad[30, :3] = -1
    ev.next = 0
    res = recheck(stream, rank, ev, bad, block=20, every=10)
    assert res["blocks"][1]["min"] == 0.7 and res["blocks"][0]["min"] == 1.0
    assert res["points"][30] == 0.7


def test_recheck_cli_exits_3_when_a_block_mean_is_below_the_floor(tmp_path, monkeypatch):
    import sys
    from simulations.approximate_hits import recall_recheck as rr
    res = {"n": 2, "mean": 0.9, "points": {0: 1.0}, "blocks": [{"start": 0, "mean": 0.92, "min": 0.7}]}
    monkeypatch.setattr(rr, "recheck", lambda *a, **k: res)
    monkeypatch.setattr(rr, "load_rank", lambda p: None)
    monkeypatch.setattr(rr, "Events", lambda *a: None)
    lab = tmp_path / "lab"
    lab.mkdir()
    np.save(lab / "ids.npy", np.arange(2))
    np.save(lab / "answer.npy", np.zeros((2, 2), np.int32))
    np.save(lab / "deep.npy", np.zeros((2, 3), np.int32))
    (lab / "labels.json").write_text('{"n": 2}')
    monkeypatch.setattr(sys, "argv", ["x", "--prep", "p", "--labels", str(lab), "--schedule", "burst", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit) as e:
        rr.main()
    assert e.value.code == 3


class CountingStatic:
    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def __call__(self, queries, k, L):
        self.calls.append((k, L))
        return self.inner(queries, k, L)


def label_with(table, initial, q, search_list, cache=None):
    ev = make()[3]
    static = CountingStatic(fb.BruteIndex(table, np.flatnonzero(initial)))
    dyn = fb.BruteIndex(table, [])
    out = fb.label_stream(np.arange(60), q, ev, static, dyn, (10, 30), search_list, static_cache=cache)
    return static, out


def test_one_static_pass_when_list_covers_deep_margin():
    table, initial, _, _ = make()
    q = np.random.default_rng(1).normal(size=(60, 8)).astype(np.float32)
    s_one, (ans1, deep1, _) = label_with(table, initial, q, 64)
    assert s_one.calls[0] == (45, 64) and (18, 64) not in s_one.calls
    s_two, _ = label_with(table, initial, q, 16)
    assert s_two.calls[:2] == [(18, 16), (45, 30)]
    s_edge, _ = label_with(table, initial, q, 45)
    assert s_edge.calls[0] == (45, 45) and (18, 45) not in s_edge.calls


def test_static_cache_is_reused(tmp_path):
    table, initial, _, _ = make()
    q = np.random.default_rng(1).normal(size=(60, 8)).astype(np.float32)
    first, (ans1, deep1, _) = label_with(table, initial, q, 64, tmp_path)
    second, (ans2, deep2, _) = label_with(table, initial, q, 64, tmp_path)
    assert first.calls[0] == (45, 64) and (45, 64) not in second.calls
    assert (ans1 == ans2).all() and (deep1 == deep2).all()
