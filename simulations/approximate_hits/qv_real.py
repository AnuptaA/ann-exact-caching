#!/usr/bin/env python3
"""The authors' QVCache (github.com/qvcache/qvcache-vldb26, built in the qvcache-vldb26 docker image) on one of our workloads:
our request stream goes through their cache (Python bindings, python backend), misses are answered with our backend's
answer for that request (exact top-k by default), and every hit is scored the way we score ours: the share of the backend's
top-k that the cache returned (retention); hit rate = served share of the requests after the warm-up.

  docker run --rm --network none -v $QV:/qv -v $REPO:/ann:ro -v $OUT:/out qvcache-vldb26 python3.10 \\
      /ann/simulations/approximate_hits/qv_real.py --cell /out/cell.json --out /out/run.json --D 0.1 --mini 4 ...

cell.json (written by qv_cells.py): db (float32 .npy), q (.npy), top (backend answers, .npy, first k columns), stream
(request ids, .npy), warmup, budget (vectors), k.
"""
import sys
import json
import time
import argparse
import threading
from pathlib import Path
import numpy as np

sys.path.insert(0, "/qv/python")
import qvcache as qvc            # noqa: E402


class AnswerBackend:
    """QVCache backend interface (search / fetch_vectors_by_ids) answering from our precomputed answers: a query vector is
    looked up (exact bytes) among the stream's requests; distances are squared L2 as DiskANN reports them."""

    def __init__(self, db, q, top, stream, k):
        self.db, self.top, self.k = db, top, k
        self.by_bytes = {}
        for r in np.unique(stream):
            self.by_bytes.setdefault(np.asarray(q[r], np.float32).tobytes(), int(r))
        self.n_search = 0
        self.n_fetched = 0          # 11-27: vectors QVCache fetches from the backend to insert (throughput replays charge them as reads)
        self.lock = threading.Lock()

    def search(self, query, K):
        r = self.by_bytes[np.asarray(query, np.float32)[:self.db.shape[1]].tobytes()]
        ids = np.asarray(self.top[r][:K], dtype=np.int64)
        v = np.asarray(self.db[ids], np.float32)
        d = ((v - np.asarray(query, np.float32)[None, :self.db.shape[1]]) ** 2).sum(axis=1).astype(np.float32)
        with self.lock:
            self.n_search += 1
        return ids.astype(np.uint32), d

    def fetch_vectors_by_ids(self, ids):
        with self.lock:
            self.n_fetched += len(ids)
        return [np.asarray(self.db[int(i)], np.float32) for i in ids]


def write_base(db, path, n):
    """A small base file in the .bin format (uint32 n, uint32 dim, float32 data): QVCache fits its PCA on a 1/1000 sample of it."""
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(db), min(n, len(db)), replace=False))
    with open(path, "wb") as f:
        np.array([len(idx), db.shape[1]], dtype=np.uint32).tofile(f)
        for i in range(0, len(idx), 20000):
            np.asarray(db[idx[i:i + 20000]], np.float32).tofile(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--D", type=float, default=0.1, help="deviation_factor")
    ap.add_argument("--p", type=float, default=0.9)
    ap.add_argument("--mini", type=int, default=4)
    ap.add_argument("--pca-dim", type=int, default=16)
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--regional", type=int, default=1)
    ap.add_argument("--memory-L", type=int, default=128)
    ap.add_argument("--R", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--insert-threads", type=int, default=4)
    ap.add_argument("--strategy", default="SEQUENTIAL_LRU_ADAPTIVE")
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--capacity", type=int, default=0, help="cached points; 0: the cell's budget (qv_det_final.py sizes each "
                    "configuration at its own region count)")
    ap.add_argument("--regions-charged", type=int, default=0, help="region records the capacity was sized for (recorded only)")
    ap.add_argument("--max-regions", type=int, default=0, help="upstream max_regions: FIFO eviction of learned region thresholds above this count; 0: unlimited (upstream default and the authors' evaluation)")
    ap.add_argument("--settle-ms", type=float, default=0.0, help="wait after a miss so the async insert can finish")
    ap.add_argument("--det", action="store_true", help="deterministic: insert and theta updates synchronous and in order "
                    "(1 insert thread, no lazy theta updates, wait for the background work after every miss); needs the "
                    "patched build third_party/qvcache-det (QV_DIR)")
    ap.add_argument("--timed", action="store_true", help="record the cache-path time of every search call (ms) in the result "
                    "(key 'timing': hit, dt_ms of the requests after the warm-up; the format throughput_replay.py arms read)")
    ap.add_argument("--mem-report", default=None, help="process and container memory snapshots (before the cache exists, "
                    "after it is built, end of warm-up, end of run) as a JSON file (round m01-memory)")
    a = ap.parse_args()
    if a.det:
        a.insert_threads = 1
    cell = json.loads(Path(a.cell).read_text())
    k = cell["k"]
    db = np.load(cell["db"], mmap_mode="r")
    q = np.load(cell["q"], mmap_mode="r")
    top = np.load(cell["top"], mmap_mode="r")
    stream = np.load(cell["stream"])
    if a.max_queries:
        stream = stream[:a.max_queries]
    # PCA sample file, written once per cell. QVCache fits its PCA on a 1/1000 sample of this file: the official rate on a 10M-vector
    # database gives 10K points. 11-26: the first version wrote 50,000 vectors (base.bin) = a 50-point PCA, a handicap; the patched build
    # (--det, QV_PCA_SAMPLE_RATE=10) fits it on 10K points of a 100K-vector sample file.
    base = Path(a.cell).with_name("base.bin" if not a.det else "base_pca100k.bin")
    if not base.exists():
        write_base(db, base, 50000 if not a.det else 100000)
    capacity = a.capacity or int(cell["budget"])
    backend = AnswerBackend(db, q, top, stream, k)
    if a.mem_report:
        sys.path.insert(0, str(Path(__file__).parent))
        import mem_probe
        mem_probe.snapshot(a.mem_report, "before_cache")
    cache = qvc.QVCache(str(base), str(Path(a.out).with_suffix(".pca")), a.R, a.memory_L, 8, 8, 1.2, a.threads, a.threads, False,
                        a.p, a.D, capacity, 2, bool(a.regional), a.pca_dim, a.buckets, a.max_regions or 2 ** 63,
                        a.insert_threads, not a.det, a.mini, False, 32, qvc.Metric.L2 if hasattr(qvc, "Metric") else None, backend) \
        if hasattr(qvc, "Metric") else qvc.QVCache(str(base), str(Path(a.out).with_suffix(".pca")), a.R, a.memory_L, 8, 8, 1.2,
                                                    a.threads, a.threads, False, a.p, a.D, capacity, 2,
                                                    bool(a.regional), a.pca_dim, a.buckets, a.max_regions or 2 ** 63, a.insert_threads, not a.det,
                                                    a.mini, False, 32, backend=backend)
    if a.mem_report:
        mem_probe.snapshot(a.mem_report, "after_init", vectors=int(cache.get_number_of_vectors_in_memory_index()),
                           capacity=capacity)
    try:
        cache.set_search_strategy(getattr(qvc.SearchStrategy, a.strategy))
    except Exception as e:                     # strategy names differ between versions
        print("strategy:", e)
    hits = np.zeros(len(stream), bool)
    ret = np.zeros(len(stream))
    dts = np.zeros(len(stream))
    regions = {}
    fet = np.zeros(len(stream), np.int64)      # 11-27: backend vector fetches so far, after each request (--det: in request order)
    t0 = time.time()
    for i, r in enumerate(stream):
        qv = np.asarray(q[r], np.float32)
        t_s = time.perf_counter()
        hit, tags, _ = cache.search(qv, k)
        dts[i] = (time.perf_counter() - t_s) * 1e3
        hits[i] = bool(hit)
        if hit:
            got = np.asarray(tags, np.int64) - 1            # QVCache returns tags with a +1 offset
            ret[i] = len(set(got.tolist()) & set(np.asarray(top[r][:k], np.int64).tolist())) / k
        elif a.det:
            cache.wait_for_background()
        elif a.settle_ms:
            # wait for the asynchronous insert of this miss: until the cache's vector count has changed and been still for 2 ms,
            # at most --settle-ms (misses whose vectors are all cached never change it)
            n0 = cache.get_number_of_vectors_in_memory_index()
            t_end = time.time() + a.settle_ms / 1000.0
            last, t_last, changed = n0, time.time(), False
            while time.time() < t_end:
                time.sleep(0.0005)
                n1 = cache.get_number_of_vectors_in_memory_index()
                if n1 != last:
                    last, t_last, changed = n1, time.time(), True
                elif changed and time.time() - t_last > 0.002:
                    break
        fet[i] = backend.n_fetched
        if i + 1 == int(cell["warmup"]):
            regions["warmup_end"] = int(cache.get_number_of_active_pca_regions())
        if a.mem_report and i + 1 == int(cell["warmup"]):
            mem_probe.snapshot(a.mem_report, "warmup_end", vectors=int(cache.get_number_of_vectors_in_memory_index()))
        if i % 5000 == 0:
            print(f"{i} hits {hits[:i + 1].mean():.3f} {time.time() - t0:.0f}s vectors {cache.get_number_of_vectors_in_memory_index()}", flush=True)
    if a.mem_report:
        mem_probe.snapshot(a.mem_report, "end", vectors=int(cache.get_number_of_vectors_in_memory_index()))
    w = int(cell["warmup"])
    m = np.arange(len(stream)) >= w
    served = hits & m
    res = dict(args=vars(a), n=int(m.sum()), hit_rate=float(served.sum() / max(m.sum(), 1)),
               retention=float(ret[served].sum() / max(served.sum(), 1)), seconds=time.time() - t0,
               vectors_in_cache=int(cache.get_number_of_vectors_in_memory_index()), backend_searches=backend.n_search,
               hit_rate_all=float(hits.mean()))
    regions["end"] = int(cache.get_number_of_active_pca_regions())
    res["pca_regions"] = regions
    print("active PCA regions", regions, flush=True)
    fetched = np.diff(np.r_[0, fet])                 # per request (with --det the insert after a miss finishes before the next request)
    res["vectors_fetched_after_warmup"] = int(fetched[w:].sum())
    if a.timed:
        res["timing"] = dict(hit=hits[w:].tolist(), dt_ms=dts[w:].tolist(), fetched=fetched[w:].tolist())
    Path(a.out).write_text(json.dumps(res))
    np.savez_compressed(Path(a.out).with_suffix(".perq.npz"), hits=hits, ret=ret, dt_ms=dts, fetched=fetched)
    print(json.dumps(res), flush=True)
    import os
    os._exit(0)            # the cache's worker threads can hang the interpreter's shutdown (containers that never exited)


if __name__ == "__main__":
    main()
