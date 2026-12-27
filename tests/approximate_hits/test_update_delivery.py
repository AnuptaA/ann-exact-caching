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


def run(tmp_path, mode):
    D, stream, qa, new_id, victim, ans = build(tmp_path)
    cli = ["--preset", "v9"] + V9_CLI + CELL + ["--batch", str(BATCH), "--deliver-updates", mode]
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
                     sim.cache.cached[[new_id, victim]].copy(), qa in sim.cache.entries))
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
