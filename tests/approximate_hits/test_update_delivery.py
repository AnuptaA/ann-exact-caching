"""--deliver-updates request: an insert or delete scheduled inside a batch is in place before the next request, in the
present mask, in the cache's balls and in the backend's per-request answer."""
import numpy as np

from fixture_v9 import V9_CLI, CELL, world, N_INIT
from simulations.approximate_hits import fresh_backend as fb
from simulations.approximate_hits import online_sim as osim
from simulations.approximate_hits.backend_states import RequestLabels

T_INS, T_DEL = 2750, 2900
WARM = 1600
BATCH = 500


def build(tmp_path):
    D, stream = world(update=True)
    q = D["q"]
    qa = int(np.bincount(stream[:2600]).argmax())
    new_id = N_INIT + 7
    D["db"][new_id] = q[qa] + 1e-3
    d2 = ((q[:, None, :] - D["db"][None, :, :]) ** 2).sum(-1)
    top = np.argsort(d2, axis=1)[:, :300].astype(np.int32)
    victim = int(top[qa][3])
    assert victim < N_INIT and top[qa][0] == new_id
    stream = stream.copy()
    stream[2740], stream[2760] = qa, qa
    ev = {"t": np.array([T_INS, T_DEL]), "id": np.array([new_id, victim]), "insert": np.array([True, False])}
    D.update(rank=top, top=top, events=ev)
    # backend: exact stand-ins over the database, labels per request
    initial = D["initial"]

    class E(fb.Events):
        def __init__(self):
            self.initial, self.t, self.id, self.insert, self.next = initial, ev["t"], ev["id"], ev["insert"], 0

    static = fb.BruteIndex(D["db"], np.flatnonzero(initial))
    dyn = fb.BruteIndex(D["db"], [])
    ans, deep, _ = fb.label_stream(stream, q, E(), static, dyn, (20, 100), 16, sim_batch=1)
    folder = tmp_path / "labels"
    folder.mkdir()
    np.save(folder / "ids.npy", stream.astype(np.int64))
    np.save(folder / "answer.npy", ans)
    np.save(folder / "deep.npy", deep)
    (folder / "labels.json").write_text(f'{{"n": {len(stream)}}}')
    lab = RequestLabels(folder)
    D["truth"] = D["rank"]
    D["labels"] = lab
    D["answer"], D["rank"] = lab.initial_rows(len(q))
    D["top"] = D["rank"]
    return D, stream, qa, new_id, victim, ans


def run(tmp_path, mode, extra=()):
    D, stream, qa, new_id, victim, ans = build(tmp_path)
    cli = ["--preset", "v9"] + V9_CLI + CELL + ["--batch", str(BATCH), "--deliver-updates", mode, *extra]
    args = osim.make_parser().parse_args(cli)
    args.warmup, args.response = WARM, "recal"
    args.data_change, args.schedule = "churn", "gradual"
    osim.K_LIMIT[0] = args.max_ball_k
    sim = osim.Sim(D, stream, args)
    seen = []
    scores = sim.cache.scores
    changed = sim.cache.data_changed

    def spy_scores(qs, model):
        out = scores(qs, model)
        seen.append((len(seen), np.asarray(qs).copy(), sim.D["present"][[new_id, victim]].copy(),
                     (new_id in sim.cache._parts[qa][0], victim in sim.cache._parts[qa][0]) if qa in sim.cache._parts else None,
                     qa in sim.cache.entries))
        return out

    calls = []

    def spy_changed(ids):
        calls.append((len(seen), np.asarray(ids).copy()))
        return changed(ids)

    sim.cache.scores, sim.cache.data_changed = spy_scores, spy_changed
    sim.run("ogreedy")
    return sim, seen, calls, stream, qa, new_id, victim, ans


def test_request_mode_applies_updates_before_the_next_request(tmp_path):
    sim, seen, calls, stream, qa, new_id, victim, ans = run(tmp_path, "request")
    assert all(e for _, qs, _, _, e in seen if len(qs) in (150, 200))      # the hottest query's ball is in the cache
    # the batch [2600, 3100) is served in pieces [2600, 2750), [2750, 2900), [2900, 3100)
    sizes = [len(qs) for _, qs, _, _, _ in seen]
    assert 150 in sizes and sizes.count(150) == 2 and 200 in sizes
    pres = [p.tolist() for _, qs, p, _, _ in seen if len(qs) in (150, 200)]
    balls = [b for _, qs, _, b, _ in seen if len(qs) in (150, 200)]
    assert balls[0] == (False, True) and balls[1] == (True, True) and balls[2] == (True, False)    # the balls follow too
    assert pres == [[False, True], [True, True], [True, False]]      # present mask in each piece
    # data_changed ran for the insert and for the delete, before the piece that follows
    assert {tuple(i.tolist()) for _, i in calls} >= {(new_id,), (victim,)}
    # the request right after the insert reads its own label, which holds the inserted vector; the one before does not
    assert new_id in ans[2760][:10] and new_id not in ans[2740]
    assert victim in ans[2760] and victim not in ans[2900]
    # the same query twice around the update has different rows: labels are read by request, not by query id
    assert not np.array_equal(ans[2740], ans[2760])


def test_batch_mode_is_unchanged_by_the_flag_default(tmp_path):
    sim, seen, calls, stream, qa, new_id, victim, ans = run(tmp_path, "batch")
    pres = [p.tolist() for _, qs, p, _, _ in seen if len(qs) == BATCH]
    assert all(p == [False, True] for p in pres[:2])


def _unit_world(seed=0, n=300, dim=6, k=5, R=20, width=60):
    rng = np.random.default_rng(seed)
    db = rng.normal(size=(n + 40, dim)).astype(np.float32)
    q = rng.normal(size=(8, dim)).astype(np.float32)
    present = np.zeros(len(db), bool)
    present[:n] = True
    rank = np.argsort(((q[:, None] - db[None, :n]) ** 2).sum(-1), axis=1)[:, :width].astype(np.int32)
    D = {"db": db, "q": q, "rank": rank, "answer": rank.copy(), "present": present, "draw": np.random.default_rng(1).random(len(db)),
         "labels": object()}
    cache = osim.Cache(D, k, R, 4, 1e9)
    cache.add(0, k)
    cache.p = 1.0
    stub = type("S", (), {})()
    stub.cache, stub.D = cache, cache.D
    return D, cache, stub, db, q


def _insert_at(db, q, cache, c, frac, new_id, rank_dist_of):
    """Put vector new_id at distance dK + frac * (dEdge - dK) from center c (frac < 0: inside the ball)."""
    pe, ps, _ = cache.geo[c]
    row = cache.D["rank"][c]
    dK, dE = rank_dist_of(row[pe - 1]), rank_dist_of(row[ps - 1])
    r = dK * 0.5 if frac < 0 else (dE * 1.5 if frac > 1 else dK + frac * (dE - dK))
    u = np.ones(db.shape[1], np.float32) / np.sqrt(db.shape[1])
    db[new_id] = q[c] + u * r


def test_insert_joins_the_stored_list_by_distance():
    for case in ("ball", "shell", "outside"):
        D, cache, stub, db, q = _unit_world()
        dist = lambda i: float(np.sqrt(((db[i] - q[0]) ** 2).sum()))
        new = 310
        _insert_at(db, q, cache, 0, {"ball": -1, "shell": 0.5, "outside": 2}[case], new, dist)
        before = D["rank"][0].copy()
        pe0, ps0, _ = cache.geo[0]
        kth = before[pe0 - 1]
        D["present"][new] = True
        osim.Sim._insert_into_rows(stub, np.array([new]))
        cache.data_changed([new])
        cache.regeo(0)
        pe, ps, _ = cache.geo[0]
        ball, shell = D["rank"][0][:pe], D["rank"][0][pe:ps]
        if case == "ball":
            assert new in ball and kth in shell and len(ball) == len(before[:pe0])
        elif case == "shell":
            assert new in shell and new not in ball and np.array_equal(ball, before[:pe0])
        else:
            assert np.array_equal(D["rank"][0], before)
        sh = set(cache.shell_ids().tolist())
        if case == "shell":      # the shell sample is the per-vector draw below p, the same rule as for every shell vector
            assert (new in sh) == bool(D["draw"][new] < cache.p)
        # an insert later deleted leaves the ball and the shell again
        D["present"][new] = False
        cache.data_changed([new])
        cache.regeo(0)
        pe, ps, _ = cache.geo[0]
        assert new not in D["rank"][0][:ps][D["present"][D["rank"][0][:ps]]]
        assert D["rank"][0][:pe][D["present"][D["rank"][0][:pe]]].tolist() == before[:pe0].tolist()


def test_labels_never_rewrite_a_cached_centers_stored_list(tmp_path):
    D, cache, stub, db, q = _unit_world()
    stub.cost = {}
    stored = D["rank"][0].copy()
    fresh = np.arange(100, 100 + stored.size, dtype=np.int32)         # a different list: ids the entry never fetched
    other = D["rank"][3].copy()
    np.save(tmp_path / "ids.npy", np.array([0, 3]))
    np.save(tmp_path / "answer.npy", np.stack([fresh, fresh]))
    np.save(tmp_path / "deep.npy", np.stack([fresh, fresh]))
    (tmp_path / "labels.json").write_text('{"n": 2}')
    lab = RequestLabels(tmp_path)
    osim.Sim._refresh_labels(stub, lab, 0, 2)
    assert np.array_equal(D["rank"][0], stored)                       # entry 0: list untouched
    assert np.array_equal(D["rank"][3], fresh)                        # not an entry: its row is the fresh label
    assert np.array_equal(D["answer"][0], fresh)                       # the answer row is always the request's label
    assert stub.cost["label_rows_protected"] == 1
    # delete a ball member, then another update: the ball refills from the stored list only
    pe, ps, _ = cache.geo[0]
    D["present"][stored[0]] = False
    cache.data_changed([int(stored[0])])
    cache.regeo(0)
    pe, ps, _ = cache.geo[0]
    assert set(D["rank"][0][:ps].tolist()) <= set(stored.tolist())


def test_insert_keeps_present_vectors_and_drops_deleted_ids_first():
    D, cache, stub, db, q = _unit_world()
    row = D["rank"][0].copy()
    dist = lambda i: float(np.sqrt(((db[i] - q[0]) ** 2).sum()))
    D["present"][row[30:40]] = False                                   # ten deleted ids inside the list
    cache.regeo(0)
    _insert_at(db, q, cache, 0, -1, 310, dist)
    D["present"][310] = True
    osim.Sim._insert_into_rows(stub, np.array([310]))
    new = D["rank"][0]
    assert len(new) == len(row) and 310 in new
    assert set(row[D["present"][row]].tolist()) <= set(new.tolist())   # every present vector of the old list is still there
    assert (~D["present"][new]).sum() == 9                             # one deleted id left instead


def test_row_distance_cache_cpu_is_reported_apart():
    D, cache, stub, db, q = _unit_world()
    dist = lambda i: float(np.sqrt(((db[i] - q[0]) ** 2).sum()))
    _insert_at(db, q, cache, 0, -1, 310, dist)
    D["present"][310] = True
    osim.Sim._insert_into_rows(stub, np.array([310]))
    rec = osim.Sim._take_check(stub)
    assert rec["rowcache_cpu_s"] > 0 and rec["check_cpu_s"] >= 0 and rec["check_pairs"] == 1


def test_waiting_pairs_count_only_candidates_admitted_at_the_batch_end():
    D, cache, stub, db, q = _unit_world()
    stub.cost, stub._waiting = {}, {}
    osim.Sim._note_waiting(stub, np.array([3, 4, 0]))     # 0 is an entry
    assert sorted(stub._waiting) == [3, 4]
    row = D["rank"][3].copy()
    edge = float(((db[row[-1]] - q[3]) ** 2).sum())
    inside, outside = 310, 311
    u = np.ones(db.shape[1], np.float32) / np.sqrt(db.shape[1])
    db[inside] = q[3] + u * np.sqrt(edge) * 0.5
    db[outside] = q[3] + u * np.sqrt(edge) * 2.0
    D["present"][[inside, outside]] = True
    osim.Sim._count_waiting(stub, np.array([inside, outside]))
    assert np.array_equal(D["rank"][3], row)
    cache.add(3, 5)                                       # candidate 3 is admitted, 4 is not
    osim.Sim._close_waiting(stub)
    assert stub.cost["waiting_pairs"] == 1 and stub.cost["waiting_inserts"] == 1
    assert stub._waiting == {}


def test_waiting_edge_is_the_last_present_vector_of_a_short_list():
    D, cache, stub, db, q = _unit_world()
    stub.cost, stub._waiting = {}, {}
    osim.Sim._note_waiting(stub, np.array([3]))
    D["present"][D["rank"][3][10:]] = False               # fewer present vectors than R
    last = D["rank"][3][9]
    edge = float(((db[last] - q[3]) ** 2).sum())
    u = np.ones(db.shape[1], np.float32) / np.sqrt(db.shape[1])
    db[310] = q[3] + u * np.sqrt(edge) * 0.9
    D["present"][310] = True
    osim.Sim._count_waiting(stub, np.array([310]))
    cache.add(3, 5)
    osim.Sim._close_waiting(stub)
    assert stub.cost["waiting_pairs"] == 1
    D["present"][D["rank"][3]] = False                    # no present vector: nothing counted
    stub._waiting = {3: []}
    osim.Sim._count_waiting(stub, np.array([310]))
    assert stub._waiting == {3: []}


def test_update_parts_are_recorded_and_leave_the_run_unchanged(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    sim, *_ = run(tmp_path / "a", "request")
    recs = sim.cost["updates"]
    assert len(recs) == 2
    assert sum(r["parts"]["n_ins"] for r in recs) == 1
    assert sum(r["parts"]["n_del"] for r in recs) == 1
    for r in recs:
        parts = {k: v for k, v in r["parts"].items() if not k.startswith("n_")}
        assert "sim_presence" in parts and min(parts.values()) >= 0
        assert sum(parts.values()) <= r["cpu_s"] * 1.05 + 1e-3
    assert "check_distances" in recs[0]["parts"] or "check_distances" in recs[1]["parts"]
    served = [b["served"] for b in sim.log]

    def bare(self):
        return self.__dict__.setdefault("_update_timers", osim.UpdateTimers())

    monkeypatch.setattr(osim.Sim, "_install_update_timers", bare)
    sim2, *_ = run(tmp_path / "b", "request")
    assert [b["served"] for b in sim2.log] == served
    assert [b["served_retention_sum"] for b in sim2.log] == [
        b["served_retention_sum"] for b in sim.log]


def test_update_parts_in_lists_mode(tmp_path):
    extra = ["--delete-rule", "refill", "--insert-check", "center-hnsw", "--core-ball-mode", "fit-m"]
    sim, *_ = run(tmp_path, "request", extra)
    parts = {}
    for r in sim.cost["updates"]:
        for k, v in r["parts"].items():
            parts[k] = parts.get(k, 0) + v
    assert parts["n_ins"] == 1 and parts["n_del"] == 1
    assert "insert_handling" in parts and "data_changed_own" in parts


def test_insert_pairs_hooks_count_both_checks(tmp_path, monkeypatch):
    from simulations.approximate_hits import core_cache as cc
    from simulations.approximate_hits import insert_pairs as ip
    for obj, name in ((osim.Sim, "_insert_into_rows"), (osim.Sim, "apply_events"), (cc.CoreCache, "_apply_inserts"),
                      (cc.CoreCache, "_init_list"), (cc.CoreCache, "remove")):
        monkeypatch.setattr(obj, name, getattr(obj, name))
    ip.reset()
    ip.install(min_burst=1)
    extra = ["--delete-rule", "refill", "--insert-check", "center-hnsw", "--core-ball-mode", "fit-m"]
    sim, *_ = run(tmp_path, "request", extra)
    st = ip.S["stats"]
    assert st["inserts"] == 1 and st["entries"] > 0
    assert st["brute_pairs"] == st["both"] + st["brute_only"]
    assert st["brute_ball"] + st["brute_shell"] == st["brute_pairs"]
    assert sum(st["brute_only_cause"].values()) == st["brute_only"]
    ip.reset()
