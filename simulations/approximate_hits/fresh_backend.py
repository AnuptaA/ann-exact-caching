#!/usr/bin/env python3
"""DiskANN backend for the experiments with data updates (FreshDiskANN-style, no merge during the stream).

A static on-disk DiskANN index over the initially present vectors stays unchanged. Inserts go to an in-memory dynamic
DiskANN index (same graph settings), deletes to a delete set. A request searches both indexes at that moment, drops deleted
ids, merges by distance and returns the top answer_width ids and the top deep_width ids. Labels are made in stream order
(one row per request) and read by online_sim.py / eval_aker_real.py through --backend-stream-labels (backend_states.py).

  build   static index over the initial set                  -> <work>/static (+ base_ids.npy)
  labels  tune the search list, label the stream, recall      -> <out>/{ids,answer,deep}.npy, labels.json
  selftest  real diskannpy on a small synthetic database

  PYTHONPATH=. .venv-ann/bin/python simulations/approximate_hits/fresh_backend.py build --prep <prep> --work <dir>
"""
import sys
import hashlib
import json
import time
import argparse
import logging
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)
GRID = [10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 200, 256, 320, 400, 512, 640, 800, 1000, 1250, 1600, 2000]
GRAPH = {"spacev": (64, 100, 32), "triviaqa": (96, 100, 512)}
RECALL_FLOOR = 0.93
INF = np.float32(np.inf)


def merge(ids_a, dist_a, ids_b, dist_b, deleted, k):
    """Top k of the union of two candidate lists by distance, without deleted or repeated ids; -1 pads."""
    ids = np.concatenate([ids_a, ids_b])
    dist = np.concatenate([dist_a, dist_b]).astype(np.float32)
    ok = (ids >= 0) & ~deleted[np.where(ids >= 0, ids, 0)]
    ids, dist = ids[ok], dist[ok]
    order = np.argsort(dist, kind="stable")
    ids, dist = ids[order], dist[order]
    _, first = np.unique(ids, return_index=True)
    keep = np.sort(first)[:k]
    out = np.full(k, -1, dtype=np.int32)
    out[:len(keep)] = ids[keep]
    return out


class Events:
    """Inserts and deletes in time order; events(i) are those scheduled at or before request i."""

    def __init__(self, prep, kind, schedule):
        dc = np.load(Path(prep) / f"data_{kind}.npz")
        n = len(dc["ins_ids"])
        if schedule == "burst":
            t_ins = t_del = np.full(n, int(dc["burst_at"]))
        else:
            t_ins, t_del = dc["ins_t"], dc["del_t"]
        t = np.r_[t_ins, t_del]
        order = np.argsort(t, kind="stable")
        self.t = t[order]
        self.id = np.r_[dc["ins_ids"], dc["del_ids"]][order]
        self.insert = np.r_[np.ones(n, bool), np.zeros(n, bool)][order]
        self.initial = dc["initial"].astype(bool)
        self.next = 0

    def upto(self, i):
        stop = int(np.searchsorted(self.t, i, side="right"))
        lo, self.next = self.next, max(self.next, stop)
        return self.id[lo:self.next], self.insert[lo:self.next]

    def next_time(self):
        return int(self.t[self.next]) if self.next < len(self.t) else None


def exact_top(rank, present, k):
    """Top k of the union ranking rank (rows of ids, -1 padded) among present ids."""
    out = np.full((len(rank), k), -1, dtype=np.int32)
    for r, row in enumerate(rank):
        row = row[row >= 0]
        row = row[present[row]][:k]
        out[r, :len(row)] = row
    return out


def recall_at(truth, ans, k):
    return float(np.mean([np.intersect1d(t[:k][t[:k] >= 0], a[:k]).size / k for t, a in zip(truth, ans)]))


def exact_dist(table, ids, query):
    """Squared L2 distance of query to the stored vectors of ids (inf for -1)."""
    ids = np.asarray(ids)
    ok = ids >= 0
    x = np.asarray(table[np.where(ok, ids, 0)], dtype=np.float32)
    d = ((x - np.asarray(query, dtype=np.float32)) ** 2).sum(1)
    return np.where(ok, d, INF).astype(np.float32)


def check_distances(name, ids, dist, table, query, tol=1e-3):
    """The merge compares distances of two indexes: stop if one of them is not the exact distance."""
    ok = (np.asarray(ids) >= 0) & np.isfinite(dist)
    if not ok.any():
        return 0.0
    ref = exact_dist(table, np.asarray(ids)[ok], query)
    err = float(np.max(np.abs(ref - np.asarray(dist)[ok]) / np.maximum(ref, 1e-9)))
    if err > tol:
        raise SystemExit(f"{name}: returned distances differ from the exact ones (relative error {err:.2g}); use --recompute")
    return err


def cached_search(static, queries, k, L, cache):
    """static(queries, k, L); with a cache folder the result is kept on disk and reused by later calls."""
    if cache is None:
        return static(queries, k, L)
    digest = hashlib.sha1(np.ascontiguousarray(queries).tobytes()).hexdigest()[:12]
    path = Path(cache) / f"static_k{k}_L{L}_n{len(queries)}_{digest}.npz"
    if path.exists():
        with np.load(path) as z:
            return z["ids"], z["dist"]
    ids, dist = static(queries, k, L)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids, dist=dist)
    tmp.replace(path)
    return ids, dist


def static_lists(static, queries, margin, widths, search_list, cache=None):
    """Static answer and deep lists per unique query. When search_list covers the deep margin both passes use the same
    list size, so the answer list is the prefix of the deep one and a single search serves both."""
    k_ans, k_deep = widths
    if search_list >= margin[k_deep]:
        ids, dist = cached_search(static, queries, margin[k_deep], search_list, cache)
        return {k_deep: (ids, dist), k_ans: (ids[:, :margin[k_ans]], dist[:, :margin[k_ans]])}
    return {k: cached_search(static, queries, margin[k], max(search_list, k_deep if k == k_deep else 0), cache)
            for k in (k_ans, k_deep)}


def label_stream(stream, q, events, static, dyn, widths, search_list, rank=None, recall_every=5000,
                 recall_k=10, on_recall=None, table=None, recompute=False, sim_batch=1, warmup=0, static_cache=None):
    """Answer and deep list of the combined backend at every request, in stream order.

    static(queries, k, L) / dyn.search(queries, k, L) -> (global ids, distances); dyn.insert(ids), dyn.delete(ids);
    dyn.size counts live inserted vectors. static results are bulk-computed once per unique query and re-filtered
    against the delete set at each request; a request left with fewer candidates than asked is searched again with
    a doubled list. rank: union ranking for the recall series against the exact top-10 of the current database.
    table (vectors): with recompute, merge on exact distances from it; else the first request of each source is
    checked to return exact distances.
    sim_batch, warmup: the simulator applies database changes once per batch start (events scheduled up to that request) and
    serves the whole batch from that state; with sim_batch > 1 the labels use the same state, so a request never sees a change
    its cache has not yet applied, and repeated queries in a batch get the same label. sim_batch = 1: state at every request."""
    k_ans, k_deep = widths
    stream = np.asarray(stream, dtype=np.int64)
    n = len(stream)
    present = events.initial.copy()
    deleted = ~present
    uq, inv = np.unique(stream, return_inverse=True)
    margin = {k: k + max(8, k // 2) for k in (k_ans, k_deep)}
    big = static_lists(static, q[uq], margin, widths, search_list, static_cache)
    answer = np.full((n, k_ans), -1, dtype=np.int32)
    deep = np.full((n, k_deep), -1, dtype=np.int32)
    checked = set()
    series, stats = {}, {"static_researched": 0, "update_s": 0.0, "search_s": 0.0, "inserts": 0, "deletes": 0}
    i = 0
    while i < n:
        t0 = time.perf_counter()
        if sim_batch == 1:
            at, end = i, None
        elif i < warmup:
            at, end = -1, warmup
        else:
            at = warmup + (i - warmup) // sim_batch * sim_batch
            end = at + sim_batch
        ids, ins = events.upto(at)
        if len(ids):
            add, rem = ids[ins], ids[~ins]
            if len(add):
                dyn.insert(add)
                present[add] = True
                deleted[add] = False
            if len(rem):
                dyn.delete(rem)
                present[rem] = False
                deleted[rem] = True
            stats["inserts"] += int(len(add))
            stats["deletes"] += int(len(rem))
        stats["update_s"] += time.perf_counter() - t0
        if end is None:
            nxt = events.next_time()
            j = n if nxt is None else min(n, max(i + 1, nxt))
        else:
            j = min(n, end)
        t0 = time.perf_counter()
        batch = np.arange(i, j)
        qs = q[stream[batch]]
        d = {}
        for k, L in ((k_ans, search_list), (k_deep, max(search_list, k_deep))):
            d[k] = dyn.search(qs, margin[k], L) if dyn.size else (np.full((len(qs), 1), -1), np.full((len(qs), 1), INF))
        for r, pos in enumerate(batch):
            for k, out in ((k_ans, answer), (k_deep, deep)):
                sid, sdist = big[k][0][inv[pos]], big[k][1][inv[pos]]
                did, ddist = d[k][0][r], d[k][1][r]
                if table is not None:
                    query = q[stream[pos]]
                    if recompute:
                        sdist, ddist = exact_dist(table, sid, query), exact_dist(table, did, query)
                    else:
                        for name, ids_, dist_ in (("static", sid, sdist), ("dynamic", did, ddist)):
                            if name not in checked and (np.asarray(ids_) >= 0).any():
                                stats[f"{name}_distance_error"] = check_distances(name, ids_, dist_, table, query)
                                checked.add(name)
                out[pos] = _row(sid, sdist, did, ddist, deleted, k, static, q[stream[pos]], L_of(k, search_list, k_deep),
                                margin[k], stats)
        stats["search_s"] += time.perf_counter() - t0
        for pos in batch:
            if rank is not None and pos % recall_every == 0:
                truth = exact_top(rank[stream[pos:pos + 1]], present, recall_k)
                series[int(pos)] = recall_at(truth, answer[pos:pos + 1], recall_k)
                if on_recall is not None:
                    on_recall(int(pos), series[int(pos)])
        i = j
    stats["recall_series"] = series
    return answer, deep, stats


def L_of(k, search_list, k_deep):
    return max(search_list, k_deep) if k == k_deep else search_list


def _row(sid, sdist, did, ddist, deleted, k, static, query, L, size, stats):
    sid = np.asarray(sid)
    valid = (sid >= 0) & ~deleted[np.where(sid >= 0, sid, 0)]
    while valid.sum() < k and size < deleted.size:
        size *= 2
        sid, sdist = (a[0] for a in static(query[None], size, L))
        stats["static_researched"] += 1
        valid = (sid >= 0) & ~deleted[np.where(sid >= 0, sid, 0)]
    return merge(sid, sdist, np.asarray(did), np.asarray(ddist), deleted, k)


class BruteIndex:
    """Exact stand-in for either index (tests and the synthetic check): a set of ids over a vector table."""

    def __init__(self, table, ids):
        self.table = np.asarray(table, dtype=np.float32)
        self.ids = np.asarray(ids, dtype=np.int64)
        self.live = np.ones(len(self.ids), bool)

    @property
    def size(self):
        return int(self.live.sum())

    def insert(self, ids):
        self.ids = np.r_[self.ids, ids]
        self.live = np.r_[self.live, np.ones(len(ids), bool)]

    def delete(self, ids):
        self.live &= ~np.isin(self.ids, ids)

    def search(self, queries, k, L=None):
        ids = self.ids[self.live]
        x = self.table[ids]
        queries = np.asarray(queries, dtype=np.float32)
        d = (queries ** 2).sum(1)[:, None] - 2 * queries @ x.T + (x ** 2).sum(1)[None]
        kk = min(k, len(ids))
        part = np.argsort(d, axis=1, kind="stable")[:, :kk]
        out_i = np.full((len(queries), k), -1, dtype=np.int64)
        out_d = np.full((len(queries), k), INF, dtype=np.float32)
        out_i[:, :kk] = ids[part]
        out_d[:, :kk] = np.take_along_axis(d, part, 1)
        return out_i, out_d

    def __call__(self, queries, k, L=None):
        return self.search(queries, k, L)


def rss_mb():
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * 4096 / 2 ** 20
    except OSError:
        return 0.0


class DiskStatic:
    def __init__(self, folder, base_ids, dtype, threads, beam=32):
        from simulations.approximate_hits.diskann_aio import open_disk_index
        self.ix = open_disk_index(max_wait=3600, index_directory=str(folder), num_threads=threads, num_nodes_to_cache=0,
                                  index_prefix="ann")
        self.base_ids, self.dtype, self.threads, self.beam = base_ids, dtype, threads, beam

    def __call__(self, queries, k, L):
        x = np.ascontiguousarray(np.asarray(queries).astype(self.dtype))
        ids, dist = self.ix.batch_search(x, k_neighbors=k, complexity=max(L, k), beam_width=self.beam, num_threads=self.threads)
        ok = ids < len(self.base_ids)
        out = np.where(ok, self.base_ids[np.where(ok, ids, 0)], -1).astype(np.int64)
        return out, np.where(ok, dist, INF).astype(np.float32)


class DiskDynamic:
    """In-memory FreshVamana index; tags are database id + 1 (0 is not a valid tag)."""

    def __init__(self, table, dim, max_vectors, R, L, threads):
        import diskannpy
        self.ix = diskannpy.DynamicMemoryIndex(distance_metric="l2", vector_dtype=np.float32, dimensions=dim,
                                               max_vectors=max_vectors + 16, complexity=L, graph_degree=R,
                                               num_threads=threads)
        self.table, self.threads, self.size, self.members = table, threads, 0, set()
        self.single_s = []

    def insert(self, ids):
        x = np.ascontiguousarray(np.asarray(self.table[np.asarray(ids)], dtype=np.float32))
        tags = (np.asarray(ids) + 1).astype(np.uint32)
        timed = min(len(ids), 200)
        if len(ids) - timed >= 64:
            self.ix.batch_insert(x[:-timed], tags[:-timed], num_threads=self.threads)
            x, tags = x[-timed:], tags[-timed:]
        for v, t in zip(x, tags):
            t0 = time.perf_counter()
            self.ix.insert(v, t)
            self.single_s.append(time.perf_counter() - t0)
        self.members.update(int(i) for i in ids)
        self.size += len(ids)

    def delete(self, ids):
        for i in ids:
            if int(i) in self.members:
                self.ix.mark_deleted(np.uint32(int(i) + 1))
                self.members.discard(int(i))
                self.size -= 1

    def search(self, queries, k, L):
        x = np.ascontiguousarray(np.asarray(queries, dtype=np.float32))
        r = self.ix.batch_search(x, k_neighbors=k, complexity=max(L, k), num_threads=self.threads)
        ids, dist = np.asarray(r[0]).astype(np.int64), np.asarray(r[1]).astype(np.float32)
        ok = (ids > 0) & (ids <= len(self.table))
        return np.where(ok, ids - 1, -1), np.where(ok, dist, INF)


def load_world(prep, schedule, kind="shell"):
    from simulations.approximate_hits.prep_io import load_prep
    prep = Path(prep)
    db, q, _, _ = load_prep(prep, native=True)
    events = Events(prep, kind, schedule)
    topU = np.load(prep / "topU1000.npy")
    extra = np.load(prep / f"rank_extra_{kind}.npz")
    width = extra["rows"].shape[1] if len(extra["flagged"]) else topU.shape[1]
    rank = np.full((len(topU), width), -1, dtype=np.int32)
    rank[:, :topU.shape[1]] = topU
    if len(extra["flagged"]):
        rank[extra["flagged"]] = extra["rows"]
    return db, q, events, rank


def family(prep):
    name = Path(prep).name
    return next(f for f in GRAPH if name.startswith(f))


def build(a):
    import diskannpy
    db, q, events, rank = load_world(a.prep, a.schedule)
    R, L, pq = GRAPH[family(a.prep)]
    pq = a.pq_bytes or pq
    work = Path(a.work)
    (work / "static").mkdir(parents=True, exist_ok=True)
    base_ids = np.flatnonzero(events.initial).astype(np.int64)
    np.save(work / "static" / "base_ids.npy", base_ids)
    data = np.ascontiguousarray(db[base_ids])
    t0 = time.time()
    diskannpy.build_disk_index(data=data, distance_metric="l2", index_directory=str(work / "static"), complexity=L,
                               graph_degree=R, search_memory_maximum=pq * len(base_ids) / 1e9,
                               build_memory_maximum=a.build_gb, num_threads=a.threads, pq_disk_bytes=0, index_prefix="ann")
    (work / "static" / "pq.json").write_text(json.dumps({"pq_bytes": pq}))
    (work / "build.json").write_text(json.dumps({"n_base": int(len(base_ids)), "R": R, "L": L, "pq_bytes": pq,
                                                 "build_s": time.time() - t0, "build_gb": a.build_gb}, indent=1))
    logger.info(f"built {len(base_ids)} vectors in {time.time() - t0:.0f} s")


def tune_list(static, q, rank, present, target, rng_seed=1, n=5000, start=0):
    rng = np.random.default_rng(rng_seed)
    pick = rng.choice(len(q), min(n, len(q)), replace=False)
    truth = exact_top(rank[pick], present, 10)
    curve = {}
    for L in [g for g in GRID if g >= start]:
        ids, _ = static(q[pick], 10, L)
        curve[L] = recall_at(truth, ids, 10)
        logger.info(f"L {L}: recall@10 {curve[L]:.4f}")
        if curve[L] >= target:
            return L, curve
    raise SystemExit("target recall not reached on the initial database")


def labels(a):
    db, q, events, rank = load_world(a.prep, a.schedule)
    R, L, _ = GRAPH[family(a.prep)]
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base_ids = np.load(work / "static" / "base_ids.npy")
    dtype = db.dtype if db.dtype in (np.int8, np.uint8) else np.float32
    static = DiskStatic(work / "static", base_ids, dtype, a.threads)
    full = np.asarray(np.load(Path(a.prep) / "streams.npz")[a.stream], dtype=np.int64)
    a.sim_warmup = a.sim_warmup if a.sim_warmup is not None else min(20000, len(full) // 5)
    stream = full[:a.max_requests]
    sl, curve = tune_list(static, q, rank, events.initial, a.target, start=a.tune_from)
    n_ins = int(events.insert.sum())
    rss0 = rss_mb()
    dyn = DiskDynamic(db, db.shape[1], n_ins, R, L, a.threads)
    series = {}

    def show(pos, r):
        print(f"recall@10 at request {pos}: {r:.4f}", flush=True)

    ans, deep, stats = label_stream(stream, q, events, static, dyn, (a.answer_width, a.deep_width), sl, rank=rank,
                                    recall_every=a.recall_every, on_recall=show, table=db,
                                    recompute=a.recompute, sim_batch=a.sim_batch, warmup=a.sim_warmup,
                                    static_cache=work / "static_cache")
    series = stats.pop("recall_series")
    rec = {"series": {str(k): v for k, v in series.items()}, "mean": float(np.mean(list(series.values()))),
           "min": float(min(series.values())), "every": a.recall_every, "floor": RECALL_FLOOR}
    np.save(out / "ids.npy", stream.astype(np.int64))
    np.save(out / "answer.npy", ans)
    np.save(out / "deep.npy", deep)
    meta = {"n": int(len(stream)), "answer_width": a.answer_width, "deep_width": a.deep_width, "search_list": sl,
            "tune_curve": {str(k): v for k, v in curve.items()}, "schedule": a.schedule, "sim_batch": a.sim_batch, "sim_warmup": a.sim_warmup, "recall": rec,
            "dynamic_index": {"vectors": int(dyn.size), "inserted": int(n_ins), "R": R, "L": L,
                              "rss_mb_after": rss_mb(), "rss_mb_before": rss0,
                              "bytes_estimate": int(n_ins * (db.shape[1] * 4 + R * 4))},
            "insert_single_us": {"n": len(dyn.single_s), "mean": 1e6 * float(np.mean(dyn.single_s)),
                                 "p50": 1e6 * float(np.median(dyn.single_s))},
            "stats": stats, "base": json.loads((work / "build.json").read_text())}
    (out / "labels.json").write_text(json.dumps(meta, indent=1))
    logger.info(f"labels written to {out}: recall mean {rec['mean']:.4f} min {rec['min']:.4f}")
    if rec["min"] < RECALL_FLOOR:
        logger.warning(f"single-request points reach {rec['min']:.2f}; the A6 rule is the block mean (recall_recheck.py)")


def selftest(a):
    """Real diskannpy on a small synthetic database: no deleted ids, inserted points found, recall against exact."""
    import tempfile
    import diskannpy
    rng = np.random.default_rng(0)
    n, d, ni = 6000, 16, 1500
    table = rng.normal(size=(n + ni, d)).astype(np.float32)
    initial = np.zeros(n + ni, bool)
    initial[:n] = True
    dele = rng.choice(n, 800, replace=False)

    class Ev(Events):
        def __init__(self):
            self.initial = initial
            self.t = np.r_[np.full(ni, 100), np.full(len(dele), 100)]
            self.id = np.r_[np.arange(n, n + ni), dele]
            self.insert = np.r_[np.ones(ni, bool), np.zeros(len(dele), bool)]
            self.next = 0

    ev = Ev()
    with tempfile.TemporaryDirectory() as tmp:
        diskannpy.build_disk_index(data=table[:n], distance_metric="l2", index_directory=tmp, complexity=64, graph_degree=32,
                                   search_memory_maximum=0.01, build_memory_maximum=2, num_threads=2, pq_disk_bytes=0,
                                   index_prefix="ann")
        static = DiskStatic(tmp, np.arange(n), np.float32, 2)
        dyn = DiskDynamic(table, d, ni, 32, 64, 2)
        q = rng.normal(size=(200, d)).astype(np.float32)
        stream = np.arange(200)
        ans, deep, stats = label_stream(stream, q, ev, static, dyn, (20, 60), 64, table=table)
    live = initial.copy()
    live[dele] = False
    live[n:] = True
    assert not np.isin(ans[100:], dele).any() and not np.isin(deep[100:], dele).any()
    assert (ans >= 0).all() and (deep >= 0).all()
    exact = BruteIndex(table, np.flatnonzero(live))
    truth = exact.search(q[100:], 10)[0]
    r = recall_at(truth, ans[100:], 10)
    logger.info(f"selftest recall@10 {r:.3f}, {stats}")
    assert r > 0.85, r
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build", "labels", "selftest"])
    ap.add_argument("--prep")
    ap.add_argument("--work")
    ap.add_argument("--out")
    ap.add_argument("--schedule", choices=["burst", "gradual"], default="burst")
    ap.add_argument("--stream", default="trace")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--build-gb", type=int, default=90)
    ap.add_argument("--pq-bytes", type=int, default=0)
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--tune-from", type=int, default=0, help="skip grid values below this search list")
    ap.add_argument("--answer-width", type=int, default=20)
    ap.add_argument("--deep-width", type=int, default=120)
    ap.add_argument("--recall-every", type=int, default=5000)
    ap.add_argument("--sim-batch", type=int, default=1, help="1: state at every request (--deliver-updates request); n > 1: state at the start of each simulator batch of n")
    ap.add_argument("--sim-warmup", type=int, default=None, help="simulator --warmup (default min(20000, stream / 5))")
    ap.add_argument("--recompute", action="store_true", help="merge on exact distances from the stored vectors")
    ap.add_argument("--max-requests", type=int, default=None)
    a = ap.parse_args()
    {"build": build, "labels": labels, "selftest": selftest}[a.phase](a)


if __name__ == "__main__":
    main()
