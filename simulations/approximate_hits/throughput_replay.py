#!/usr/bin/env python3
"""Closed-loop throughput of a cache in front of the real DiskANN backend (doc 9ap), by replay.

A timed cache run (online_sim --timing-every 1) recorded, for every request after the warm-up, whether it was
a hit and how long the cache path took (dt_ms). This script replays those requests in order:
  - one "cache thread" (the main process) handles requests one at a time and spends each request's measured
    cache-path time (a busy wait; hits finish here);
  - a miss is sent to a pool of backend worker processes that run the REAL DiskANN search (answers discarded;
    DiskANN's Python binding holds the GIL, hence processes), so SSD reads and CPU are real;
  - closed loop: at most --clients requests are in flight; the next request starts when one finishes.
Reports completed requests per second (QPS) and the latency (issue to completion) percentiles. "none" = no cache
(every request goes straight to the backend, cache time 0). Same backend processes and node-cache setting for
every arm. Needs a quiet machine.
11-30 --cache-workers W: W cache processes instead of the one cache thread (a cache serving requests in parallel; the same W for
every arm); each result reports the cache's busy time (cache_cpu_s) and its utilization (cache_util = busy / (W x wall)).

  PYTHONPATH=. .venv-ann/bin/python simulations/approximate_hits/throughput_replay.py --workload tripclick-ip \
      --arm none --arm ours=<run.json> --arm aker=<run.json> --clients 16 --n 20000
"""
import os
import sys
import json
import time
import argparse
import logging
import multiprocessing as mp
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


MIN_BACKEND_SHARE = 0.9
MIN_DEVICE_GB = 0.05
SHARE_ATTEMPTS = 3


def device_of(path) -> str:
    """Name of the whole block device that holds path (a partition maps to its parent disk)."""
    st = os.stat(path)
    link = Path(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}").resolve()
    if (link / "partition").exists():
        link = link.parent
    return link.name


def share_is_valid(io) -> bool:
    """False when the device was not found or other processes read more than 10% of its bytes during an arm."""
    if io is None:
        return False
    if io["backend_share"] is None or io["device_gb"] <= MIN_DEVICE_GB:
        return True
    return io["backend_share"] >= MIN_BACKEND_SHARE


class DiskShare:
    """11-29: bytes read from the data disk during an arm, by the whole host (/proc/diskstats) and by the backend (the DiskANN worker
    processes' /proc/<pid>/io, or the pgvector container's cgroup io.stat). With the other disk users paused (quiet_disk.sh /
    quiet_tp.sh) the backend's share is ~1; a low share means another job's reads competed with the measurement."""

    def __init__(self, pids=(), container=None, dev="nvme0n1"):
        import subprocess
        self.dev, self.pids, self.cg = dev, list(pids), None
        p = Path(f"/sys/block/{dev}/dev")
        self.majmin = p.read_text().strip() if p.exists() else None
        if container:
            try:
                cid = subprocess.run(["docker", "inspect", container, "--format", "{{.Id}}"], capture_output=True, text=True,
                                     check=True).stdout.strip()
                cg = Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/io.stat")
                self.cg = cg if cg.exists() else None
            except (OSError, subprocess.CalledProcessError):
                self.cg = None

    def read(self):
        import re
        dev = None
        for l in open("/proc/diskstats"):
            f = l.split()
            if f[2] == self.dev:
                dev = int(f[5]) * 512
        be = 0
        if self.cg is not None and self.majmin:
            for l in self.cg.read_text().splitlines():
                f = l.split()
                if f and f[0] == self.majmin:
                    be += int(dict(x.split("=", 1) for x in f[1:] if "=" in x).get("rbytes", 0))
        for pid in self.pids:
            try:
                be += int(re.search(r"read_bytes: (\d+)", open(f"/proc/{pid}/io").read()).group(1))
            except (OSError, AttributeError):
                pass
        return dev, be

    def delta(self, before):
        (d0, b0), (d1, b1) = before, self.read()
        if d0 is None or d1 is None:
            return None
        dg = (d1 - d0) / 1e9
        return {"device_gb": dg, "backend_gb": (b1 - b0) / 1e9, "backend_share": (b1 - b0) / (d1 - d0) if d1 > d0 else None}
RES = Path("simulations/approximate_hits/results")


def query_file(w):
    """q.npy of the workload's prep, else the ESCI query vectors (online_sim.load)."""
    f = w.prep_dir / "q.npy"
    return f if f.exists() else Path("datasets/esci/data_vectors/esci_queries.npy")


def proc_state(pid):
    out = {}
    for name in ("status", "wchan", "io"):
        try:
            text = Path(f"/proc/{pid}/{name}").read_text()
        except OSError:
            continue
        out[name] = [ln for ln in text.splitlines() if name != "status" or ln.startswith(("State", "VmRSS"))] \
            if name != "wchan" else text
    return out


def aio_usage():
    try:
        return Path("/proc/sys/fs/aio-nr").read_text().strip(), Path("/proc/sys/fs/aio-max-nr").read_text().strip()
    except OSError:
        return None


def start_beat(what, every=30):
    """Logs a progress line while a start-up step runs, until the returned event is set."""
    import threading
    stop = threading.Event()

    def beat():
        t0 = time.time()
        while not stop.wait(every):
            logger.info(f"{what}: {time.time() - t0:.0f} s, aio {aio_usage()}, {proc_state(os.getpid())}")

    threading.Thread(target=beat, daemon=True).start()
    return stop


def wait_ready(done, procs, timeout):
    """One ready message per backend process, each within timeout s (the index opens are serialized: a node cache that is
    not prepared makes every open read the disk for minutes). On a timeout the state of every process is logged before exiting."""
    import queue
    for n in range(len(procs)):
        try:
            done.get(timeout=timeout)
        except queue.Empty:
            logger.error(f"{n} of {len(procs)} backend processes ready, none new in {timeout:.0f} s, aio {aio_usage()}")
            for p_ in procs:
                logger.error(f"pid {p_.pid} alive {p_.is_alive()} {proc_state(p_.pid)}")
            raise SystemExit("backend processes did not start in time")


def worker(info, qfile, jobs, done, dtype):
    if info.get("backend") == "pgvector":
        return pg_worker(info, qfile, jobs, done)
    if info.get("backend") == "s3v":
        return s3v_worker(info, qfile, jobs, done)
    if info.get("backend") == "lance":
        return lance_worker(info, qfile, jobs, done)
    from simulations.approximate_hits.diskann_aio import open_disk_index
    q = np.load(qfile, mmap_mode="r")
    stop_beat = start_beat(f"worker {os.getpid()} opening the index")
    ix = open_disk_index(max_wait=3600, index_directory=info["index_dir"], num_threads=2,
                         num_nodes_to_cache=info.get("nodes", 0), cache_mechanism=1 if info.get("nodes", 0) else 0,
                         index_prefix="ann")
    stop_beat.set()
    logger.info(f"worker {os.getpid()} ready")
    done.put(("ready", 0, 0.0))
    reader = None
    while True:
        job = jobs.get()
        if job is None:
            return
        i, qi, k = job
        if i == -3:                       # doc 9as: re-read qi vectors (random 4 KB sectors of the disk index, O_DIRECT)
            if reader is None:
                reader = SectorReader(str(Path(info["index_dir"]) / "ann_disk.index"))
            reader.read(qi)
            done.put(("bg", i, time.perf_counter()))
            continue
        # a deep list of k > L needs a search list of at least k (SPACEV / ESCI: L 100 < 128)
        ix.search(np.ascontiguousarray(q[qi], dtype=dtype), k_neighbors=k, complexity=max(info["L"], k),
                  beam_width=info["W"])
        done.put(("bg" if i < -1 else "done", i, time.perf_counter()))


def pg_worker(info, qfile, jobs, done):
    """11-28 --backend pgvector: one PostgreSQL connection (pgvector/pg_container.sh, Unix socket) per backend process. A search is
    ORDER BY embedding <-> q LIMIT k at hnsw.ef_search max(tuned, k); a re-read of m vectors fetches m random rows by id (the id btree
    index), the way a cache fetches the vectors it chose (ours) or a miss's answer vectors (QVCache)."""
    import psycopg
    q = np.load(qfile, mmap_mode="r")
    c = psycopg.connect(host=info["sock"], user="postgres", dbname="postgres", autocommit=True)
    c.execute("SET enable_seqscan = off")
    c.execute("SET max_parallel_workers_per_gather = 0")
    table, cur_ef, rng = info["table"], None, np.random.default_rng()
    retries = [0]

    def run(sql, params):
        """11-30: with shared_buffers 128 kB (16 buffers: the Aker paper's setting) 8 concurrent scans can pin them all, and PostgreSQL
        then fails a statement with 'no unpinned buffers available'; retry it after 2 ms (counted, reported every 100)"""
        while True:
            try:
                return c.execute(sql, params, prepare=True).fetchall()
            except psycopg.errors.InternalError_ as e:
                if "no unpinned buffers" not in str(e):
                    raise
                retries[0] += 1
                if retries[0] % 100 == 1:
                    print(f"pg worker {os.getpid()}: {retries[0]} statements retried (no unpinned buffers)", file=sys.stderr, flush=True)
                time.sleep(0.002)

    done.put(("ready", 0, 0.0))
    while True:
        job = jobs.get()
        if job is None:
            return
        i, qi, k = job
        if i == -3:
            run(f"SELECT embedding FROM {table} WHERE id = ANY(%s)", (rng.integers(0, info["n_db"], size=int(qi)).tolist(),))
            done.put(("bg", i, time.perf_counter()))
            continue
        ef = max(int(info["ef"]), int(k))
        if ef != cur_ef:
            c.execute(f"SET hnsw.ef_search = {ef}")
            cur_ef = ef
        v = "[" + ",".join("%.9g" % x for x in np.asarray(q[qi], np.float32).tolist()) + "]"
        run(f"SELECT id FROM {table} ORDER BY embedding <-> %s::vector LIMIT {int(k)}", (v,))
        done.put(("bg" if i < -1 else "done", i, time.perf_counter()))


def s3v_worker(info, qfile, jobs, done):
    """12-01 --backend s3v: Amazon S3 Vectors (s3v/s3v_load.py), one client per backend process, real API calls over the network: a
    search is QueryVectors at topK k (paged above 100 results, as a client must); a re-read of m vectors is GetVectors of m random
    keys with their data, 100 keys per call (the way a cache fetches the vectors it chose, or a miss's answer vectors)."""
    sys.path.insert(0, str(Path(__file__).parent / "s3v"))
    from s3v_load import client, BUCKET
    q = np.load(qfile, mmap_mode="r")
    c = client(pool=4)
    rng = np.random.default_rng()
    index, n_db = info["index"], int(info["n_db"])
    done.put(("ready", 0, 0.0))
    while True:
        job = jobs.get()
        if job is None:
            return
        i, qi, k = job
        if i == -3:
            m = int(qi)
            for c0 in range(0, m, 100):
                keys = [str(x) for x in rng.integers(0, n_db, size=min(100, m - c0))]
                c.get_vectors(vectorBucketName=BUCKET, indexName=index, keys=keys, returnData=True)
            done.put(("bg", i, time.perf_counter()))
            continue
        x = np.asarray(q[qi], np.float32).tolist()
        tok, got = None, 0
        while True:
            kw = dict(vectorBucketName=BUCKET, indexName=index, queryVector={"float32": x}, topK=int(k))
            if tok:
                kw["nextToken"] = tok
            r = c.query_vectors(**kw)
            got += len(r["vectors"])
            tok = r.get("nextToken")
            if not tok or got >= k:
                break
        done.put(("bg" if i < -1 else "done", i, time.perf_counter()))


def lance_worker(info, qfile, jobs, done):
    """12-02 --backend lance: LanceDB on S3 (lance/lance_backend.py), one LanceDB connection and index cache per backend process
    (run the replay with a Python that has lancedb, e.g. /dev/shm/venv-lance): a search at limit 10 is the workload's tuned query
    (nprobes, refine_factor: full vectors read from S3 to re-rank); a deeper limit k is ours' miss query (refine_factor
    max(1, ceil(10 refine / k))); a re-read of m vectors takes m random rows' vectors from S3 (the way a cache fetches the vectors it
    chose, or a miss's answer vectors)."""
    sys.path.insert(0, str(Path(__file__).parent / "lance"))
    from lance_backend import Backend, deep_refine
    q = np.load(qfile, mmap_mode="r")
    be = Backend(info["table"])
    ds = be.tbl.to_lance()
    rng = np.random.default_rng()
    P, R = int(info["nprobes"]), int(info["refine"])
    # 12-02: fill this process's index cache with every IVF partition first (one query probing all of them), so that every arm runs
    # on a warm cache, as the single-client latency runs did (lance_backend.py latency --warm 500)
    nparts = json.loads((RES / "backends" / "lance" / info["table"] / "index.json").read_text())["num_partitions"][0]
    be.search(q[0], 10, int(nparts), R)
    done.put(("ready", 0, 0.0))
    while True:
        job = jobs.get()
        if job is None:
            return
        i, qi, k = job
        if i == -3:
            ds.take(np.sort(rng.integers(0, be.n, size=int(qi))).tolist(), columns=["vector"])
            done.put(("bg", i, time.perf_counter()))
            continue
        be.search(q[qi], int(k), P, R if int(k) <= 10 else deep_refine(R, int(k)))
        done.put(("bg" if i < -1 else "done", i, time.perf_counter()))


class SectorReader:
    """Random 4 KB reads of the disk index with O_DIRECT (no page cache), 8 at a time: the cost of re-reading
    vectors chosen for the cache (one read per vector: an upper bound when several nodes share a sector)."""
    def __init__(self, path, threads=8):
        import os
        import mmap
        from concurrent.futures import ThreadPoolExecutor
        self.os = os
        self.fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        self.n_sec = os.fstat(self.fd).st_size // 4096
        self.bufs = [mmap.mmap(-1, 4096) for _ in range(threads)]
        self.pool = ThreadPoolExecutor(threads)
        self.rng = np.random.default_rng()

    def read(self, m):
        secs = self.rng.integers(1, self.n_sec, size=int(m))
        nb = len(self.bufs)
        list(self.pool.map(lambda j: [self.os.preadv(self.fd, [self.bufs[j]], int(x) * 4096) for x in secs[j::nb]],
                           range(nb)))


def spin(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def cache_worker(creq, jobs, done):
    """11-30 --cache-workers W: one of W cache processes (choice (a): a parallel cache, as many workers as backend
    processes). Takes requests (index, query id, cache-path seconds, hit, audited, vectors to re-read, k of a miss) from creq,
    spends the measured cache-path time (busy wait), finishes a hit here and hands a miss to the backend queue; audits and vector
    re-reads are queued as background work, as in the single-thread model. Started with the backend processes (before any queue is
    used), so one set serves every arm."""
    while True:
        job = creq.get()
        if job is None:
            return
        i, qi, d, h, au, m, k_miss = job
        if d > 0:
            spin(d)
        if h:
            done.put(("done", i, time.perf_counter()))
            if au:
                jobs.put((-2 - i, qi, 10))
        else:
            jobs.put((i, qi, k_miss))
        for c0 in range(0, m, 64):
            jobs.put((-3, min(64, m - c0), 0))


def run_arm_workers(name, hit, dt, qids, clients, jobs, done, creq, W, audit=None, k_miss=10, fetch=None, per_batch=0):
    """run_arm with W cache processes instead of the main process as the one cache thread: the main process only keeps at most
    `clients` requests in the system (waiting for a cache process, in one, or at the backend); a request's latency includes its wait
    for a free cache process. W = 1 is the single-thread model with two extra queue hops per request."""
    n = len(qids)
    au = np.zeros(n, bool) if audit is None else (np.asarray(audit, bool) & np.asarray(hit, bool))
    fe = np.zeros(n, np.int64) if fetch is None else np.asarray(fetch, np.int64)
    n_bg = int(au.sum()) + int(np.sum((fe + 63) // 64))
    issue = np.zeros(n)
    finish = np.zeros(n)
    inflight = ndone = bg_done = 0

    def drain(block):
        nonlocal inflight, ndone, bg_done
        try:
            kind, i, t = done.get(block=True, timeout=60) if block else done.get_nowait()
        except Exception:
            return False
        if kind == "bg":
            bg_done += 1
            return True
        finish[i] = t
        inflight -= 1
        ndone += 1
        return True

    t0 = time.perf_counter()
    for i in range(n):
        while inflight >= clients:
            drain(True)
        while drain(False):
            pass
        issue[i] = time.perf_counter()
        creq.put((i, int(qids[i]), float(dt[i]), bool(hit[i]), bool(au[i]), int(fe[i]), int(k_miss)))
        inflight += 1
    while ndone < n or bg_done < n_bg:
        drain(True)
    wall = time.perf_counter() - t0
    r = _arm_stats(name, hit, issue, finish, t0, wall, n, clients, audit, k_miss, fetch, per_batch)
    r.update(cache_workers=W, cache_cpu_s=float(np.sum(dt)), cache_util=float(np.sum(dt)) / (W * wall))
    return r


def _arm_stats(name, hit, issue, finish, t0, wall, n, clients, audit, k_miss, fetch, per_batch):
    lat = (finish - issue) * 1e3
    extra = {}
    if per_batch:
        # throughput of each batch: requests of the batch / time between the completion of the previous and the batch's last
        # request (completion order sorted; the closed loop finishes requests nearly in order)
        fs = np.sort(finish - t0)
        edges = np.arange(per_batch, n + 1, per_batch) - 1
        ends = fs[edges]
        starts = np.r_[0.0, ends[:-1]]
        extra = {"batch_qps": (per_batch / np.maximum(ends - starts, 1e-9)).tolist(),
                 "batch_mean_ms": [float(lat[b:b + per_batch].mean()) for b in range(0, len(edges) * per_batch, per_batch)]}
    return {**extra, "arm": name, "n": n, "wall_s": wall, "qps": n / wall, "hit_rate": float(np.mean(hit)),
            "audits": int(audit.sum()) if audit is not None else 0, "k_miss": k_miss,
            "vector_rereads": int(fetch.sum()) if fetch is not None else 0,
            "mean_ms": float(lat.mean()), "p50_ms": float(np.percentile(lat, 50)), "p90_ms": float(np.percentile(lat, 90)),
            "p99_ms": float(np.percentile(lat, 99)), "clients": clients}


def run_arm(name, hit, dt, qids, clients, jobs, done, audit=None, k_miss=10, fetch=None, per_batch=0):
    """audit (doc 9as, I/O-complete): requests whose hit is audited; each audit is a real backend search issued as
    background work (it occupies a backend process but no client waits for it). Misses search with k_miss results
    (a deep list taken from the answer search costs the same at L >= k_miss). Wall time runs until the background
    work is done too."""
    n = len(qids)
    issue = np.zeros(n)
    finish = np.zeros(n)
    inflight = 0
    ndone = 0
    bg_out = 0

    def drain(block):
        nonlocal inflight, ndone, bg_out
        try:
            kind, i, t = done.get(block=block, timeout=60 if block else None) if block else done.get_nowait()
        except Exception:
            return False
        if kind == "bg":
            bg_out -= 1
            return True
        finish[i] = t
        inflight -= 1
        ndone += 1
        return True

    t0 = time.perf_counter()
    for i in range(n):
        while inflight >= clients:
            drain(True)
        while drain(False):
            pass
        issue[i] = time.perf_counter()
        if dt[i] > 0:
            spin(dt[i])                       # the cache thread's work on this request
        if hit[i]:
            finish[i] = time.perf_counter()
            ndone += 1
            if audit is not None and audit[i]:
                jobs.put((-2 - i, int(qids[i]), 10))
                bg_out += 1
        else:
            jobs.put((i, int(qids[i]), k_miss))
            inflight += 1
        if fetch is not None and fetch[i] > 0:
            m = int(fetch[i])
            for c0 in range(0, m, 64):            # background vector re-reads, in chunks of 64
                jobs.put((-3, min(64, m - c0), 0))
                bg_out += 1
    while inflight > 0 or bg_out > 0:
        drain(True)
    wall = time.perf_counter() - t0
    return _arm_stats(name, hit, issue, finish, t0, wall, n, clients, audit, k_miss, fetch, per_batch)


def main():
    from simulations.approximate_hits.workloads import get
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--arm", action="append", required=True, help="none | name=<timed run json>")
    ap.add_argument("--clients", type=int, nargs="+", default=[16])
    ap.add_argument("--backend-procs", type=int, default=8)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--nodes", type=int, default=None, help="backend node cache (default: the workload's base node cache)")
    ap.add_argument("--device", default=None, help="block device the backend reads (default: the device of the DiskANN index file)")
    ap.add_argument("--node-arm", action="append", default=[], metavar="NAME=NODES",
                    help="a no-cache backend arm with NODES cached nodes, replayed in this same invocation (own backend processes, "
                         "started after the arms of the default node count, same clients and requests)")
    ap.add_argument("--index-dir", default=None, help="DiskANN index folder (default: the workload's); a folder of links to the "
                    "index with a shorter ann_sample_data.bin makes the node-cache list generation (8 processes, one after "
                    "another) take minutes instead of an hour")
    ap.add_argument("--io-complete", action="store_true",
                    help="doc 9as: audited hits of runs logged with --log-served become background searches; misses of "
                         "arms named ours* search with k = --k-deep")
    ap.add_argument("--k-deep", type=int, default=128)
    ap.add_argument("--stream-name", default=None, help="stream of the workload's streams.npz (default: the workload's)")
    ap.add_argument("--warm", type=int, default=None, help="requests before the replayed ones (default min(20000, len/5))")
    ap.add_argument("--per-batch", type=int, default=0, help="also report the throughput of every batch of this many requests")
    ap.add_argument("--skip", type=int, default=0,
                    help="11-28: start the replay this many recorded requests after the warm-up (e.g. the last 20,000 of a stream: the "
                         "steady state, where the first 20,000 still include the cache filling up); every arm's per-request record is "
                         "shifted the same way")
    ap.add_argument("--no-reread", action="store_true", help="--io-complete without the vector re-reads")
    ap.add_argument("--pace-rereads", action="store_true",
                    help="11-27: a batch's re-reads (vectors of entries chosen at the batch's end) are spread evenly over the next batch's "
                         "requests, as a cache would pace its background reads, instead of all being queued at once at the batch's end "
                         "(which made queries wait behind them: p99 0.7-3.7 s). Same total reads.")
    ap.add_argument("--fetch-reads", action=argparse.BooleanOptionalAction, default=True,
                    help="11-27: arms whose timing lists per-request vector fetches (QVCache: it fetches each miss's answer vectors "
                         "from the backend to insert them; qv_fetch_runs.py) issue those fetches as background reads right after the "
                         "request, the same charge as ours")
    ap.add_argument("--backend", choices=["diskann", "pgvector", "s3v", "lance"], default="diskann",
                    help="11-28: pgvector = PostgreSQL + pgvector HNSW (pgvector/pg_container.sh MODE=serve), table and hnsw.ef_search "
                         "from results/backends/<w>/pgvector.json")
    ap.add_argument("--pg-sock", default="/data/pgv/sock")
    ap.add_argument("--pg-prewarm", action="store_true",
                    help="11-29: before the backend processes start, load the table's HNSW index into shared buffers and read the "
                         "table into the OS page cache (pg_prewarm), as pg_latency.py --prewarm --prewarm-heap (the host deployment)")
    ap.add_argument("--cache-workers", type=int, default=0,
                    help="11-30: W >= 1 cache processes serve the cache path in parallel (each request's measured time, a hit finishes "
                         "there, a miss goes to the backend); the same W for every arm. 0 (default): the main process is the one cache "
                         "thread (the model of every replay before 11-30)")
    a = ap.parse_args()
    w = get(a.workload)
    if a.backend == "pgvector":
        pg = json.loads((RES / "backends" / w.name / "pgvector.json").read_text())
        info = {"backend": "pgvector", "table": pg["table"], "ef": int(pg["ef_search"]), "L": int(pg["ef_search"]), "W": 0,
                "n_db": int(pg["pg"]["n"]), "sock": a.pg_sock, "nodes": 0}
    elif a.backend == "s3v":
        sv = json.loads((RES / "backends" / f"{w.name}-s3v" / "s3v.json").read_text())
        ld = json.loads((RES / "backends" / "s3v" / sv["index"] / "load.json").read_text())
        info = {"backend": "s3v", "index": sv["index"], "n_db": int(ld["n"]), "L": 0, "W": 0, "nodes": 0}
    elif a.backend == "lance":
        lj = json.loads((RES / "backends" / f"{w.name}-lance" / "lance.json").read_text())
        info = {"backend": "lance", "table": lj["table"], "nprobes": int(lj["nprobes"]), "refine": int(lj["refine_factor"]),
                "L": int(lj["nprobes"]), "W": int(lj["refine_factor"]), "nodes": 0}
    else:
        info = w.backend_info()
        info["nodes"] = w.node_cache() if a.nodes is None else a.nodes
    if a.index_dir:
        info["index_dir"] = a.index_dir
    stream = np.asarray(np.load(w.prep_dir / "streams.npz")[a.stream_name or w.stream], dtype=np.int64)
    warm = a.warm if a.warm is not None else min(20000, len(stream) // 5)
    post = stream[warm + a.skip:]
    arms = []
    node_arms = {}
    for spec in a.node_arm:
        label, count = spec.split("=", 1)
        node_arms[label] = int(count)
    for spec in a.arm:
        if spec == "none":
            arms.append(("none", None))
        else:
            name, path = spec.split("=", 1)
            r = json.loads(Path(path).read_text())
            t = dict(r["timing"])
            if a.io_complete and "audit_pos" in r:
                t["audit_post"] = np.asarray(r["audit_pos"], dtype=np.int64) - r["args"]["warmup"]
            if a.io_complete and not a.no_reread and r.get("log") and "fetched" in r["log"][0]:
                # vectors the cache read for chosen candidates (ball members + shell samples), per batch: re-read
                # from disk at the batch's end (candidates are kept as ids until chosen)
                W = r["args"]["warmup"]
                # shell-sample vectors: samp_new (11-21: only ones no entry sampled already) where logged, else
                # samp_fetched (every re-coding counted: too many)
                cum = np.array([x["fetched"] + x.get("samp_new", x["samp_fetched"]) for x in r["log"]], dtype=np.int64)
                tt = np.array([x["t"] for x in r["log"]], dtype=np.int64) - W - 1
                t["reread_at"] = (tt[1:], np.diff(cum))
            if a.skip:
                for key_ in ("hit", "dt_ms", "fetched"):
                    if key_ in t:
                        t[key_] = list(t[key_])[a.skip:]
                if "audit_post" in t:
                    t["audit_post"] = np.asarray(t["audit_post"]) - a.skip
                if "reread_at" in t:
                    at_, m_ = t["reread_at"]
                    t["reread_at"] = (np.asarray(at_) - a.skip, m_)
            arms.append((name, t))
    for label in node_arms:
        arms.append((label, None))
    want = min(a.n, len(post))
    for name, t in arms:
        if t and (t.get("every", 1) != 1 or len(t["hit"]) < want):
            raise SystemExit(f"arm {name} timed every {t.get('every', 1)} request(s), {len(t['hit'])} of {want}: "
                             f"the replay needs every request timed")
    n = min([want] + [len(t["hit"]) for _, t in arms if t])
    qids = post[:n]
    if a.backend == "pgvector" and a.pg_prewarm:
        import psycopg
        with psycopg.connect(host=a.pg_sock, user="postgres", dbname="postgres", autocommit=True) as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm")
            t0 = time.time()
            nb = c.execute(f"SELECT pg_prewarm('{info['table']}_hnsw')").fetchone()[0]
            nh = c.execute(f"SELECT pg_prewarm('{info['table']}', 'read')").fetchone()[0]
            logger.info(f"prewarmed {nb} index blocks (shared buffers) and {nh} table blocks (OS cache) in {time.time() - t0:.0f} s")
    import os
    flag = os.environ.get("QUIET_FLAG")      # doc 9at: the arms need a quiet machine (quiet_tp.sh pauses other jobs once set)
    if flag:
        Path(flag).touch()
        time.sleep(15)
    groups = [(info["nodes"], [x for x in arms if x[0] not in node_arms])]
    for label in node_arms:
        groups.append((node_arms[label], [x for x in arms if x[0] == label]))
    device = a.device or device_of(Path(info["index_dir"]) / "ann_disk.index")
    logger.info(f"disk share measured on {device}")
    out = []
    for group_nodes, group_arms in groups:
        info = dict(info, nodes=group_nodes)
        ctx = mp.get_context("fork")
        jobs, done = ctx.Queue(), ctx.Queue()
        procs = [ctx.Process(target=worker, args=(info, str(query_file(w)), jobs, done, np.int8 if w.name.startswith("spacev") else np.float32), daemon=True)
                 for _ in range(a.backend_procs)]
        for p in procs:
            p.start()
        wait_ready(done, procs, float(os.environ.get("RECAL_STARTUP_TIMEOUT", 3600)))
        creq, cprocs = None, []
        if a.cache_workers > 0:
            creq = ctx.Queue()
            cprocs = [ctx.Process(target=cache_worker, args=(creq, jobs, done), daemon=True) for _ in range(a.cache_workers)]
            for p in cprocs:
                p.start()
        logger.info(f"{w.name}: {a.backend_procs} backend processes ready; L {info['L']} beam {info['W']}; {n} requests; "
                    f"{a.cache_workers or 'one (main process)'} cache worker(s)")
        n_warm = min(300, n)
        for i in range(n_warm):                                    # warm the page cache with real misses
            jobs.put((-1, int(qids[i]), 10))
        for i in range(n_warm):
            done.get(timeout=600)
        disk = DiskShare(pids=[] if a.backend in ("pgvector", "s3v", "lance") else [p.pid for p in procs],
                         container="pgv" if a.backend == "pgvector" else None, dev=device)
        for c in a.clients:
            for name, t in group_arms:
                hit = np.zeros(n, bool) if t is None else np.asarray(t["hit"][:n], bool)
                dt = np.zeros(n) if t is None else np.asarray(t["dt_ms"][:n]) / 1e3
                if t is not None and (dt > 1.0).any():
                    # a recording paused (SIGSTOP by quiet_tp.sh) inside a timed lookup records the pause: replace any
                    # cache-path time above 1 s by the median (11-23: MedRAG 0.03% QVCache, one request of 8,709 s)
                    logger.info(f"{name}: {int((dt > 1.0).sum())} cache-path times > 1 s replaced by the median")
                    dt = np.where(dt > 1.0, np.median(dt), dt)
                aud = None
                if t is not None and "audit_post" in t:
                    aud = np.zeros(n, bool)
                    ap_ = t["audit_post"]
                    aud[ap_[(ap_ >= 0) & (ap_ < n)]] = True
                km = a.k_deep if (a.io_complete and name.startswith("ours")) else 10
                fe = None
                if t is not None and "reread_at" in t:
                    fe = np.zeros(n, np.int64)
                    at, m = t["reread_at"]
                    if a.pace_rereads:
                        # each batch's re-reads spread over the requests up to the next batch end (as evenly as integers allow)
                        ends = np.sort(np.asarray(at))
                        gap = int(np.median(np.diff(ends))) if len(ends) > 1 else 1000
                        for p_, m_ in zip(at, m):
                            nxt = ends[ends > p_]
                            lo = int(p_) + 1
                            hi = int(nxt[0]) + 1 if len(nxt) else lo + gap
                            if m_ <= 0 or lo >= n or lo < 0:
                                continue
                            width = hi - lo
                            q_, r_ = divmod(int(m_), width)
                            seg = np.full(width, q_, np.int64)
                            seg[:r_] += 1
                            hi_c = min(hi, n)
                            fe[lo:hi_c] += seg[:hi_c - lo]
                    else:
                        keep = (at >= 0) & (at < n)
                        np.add.at(fe, at[keep], m[keep])
                if t is not None and a.fetch_reads and "fetched" in t:
                    ff = np.asarray(t["fetched"][:n], np.int64)
                    fe = (np.zeros(n, np.int64) if fe is None else fe)
                    fe[:len(ff)] += ff
                for attempt in range(1, SHARE_ATTEMPTS + 1):
                    io0 = disk.read()
                    if a.cache_workers > 0:
                        r = run_arm_workers(name, hit, dt, qids, c, jobs, done, creq, a.cache_workers, audit=aud, k_miss=km, fetch=fe,
                                            per_batch=a.per_batch)
                    else:
                        r = run_arm(name, hit, dt, qids, c, jobs, done, audit=aud, k_miss=km, fetch=fe, per_batch=a.per_batch)
                        r.update(cache_workers=0, cache_cpu_s=float(np.sum(dt)), cache_util=float(np.sum(dt)) / r["wall_s"])
                    r["io"] = disk.delta(io0)
                    r["nodes"] = info["nodes"]
                    r["backend"] = a.backend
                    r["io_attempts"] = attempt
                    if share_is_valid(r["io"]):
                        break
                    logger.warning(f"{name}: backend read {100 * r['io']['backend_share']:.0f}% of the disk's bytes (attempt {attempt}); "
                                   f"{'rerunning' if attempt < SHARE_ATTEMPTS else 'giving up'}")
                else:
                    raise SystemExit(f"{name}: backend share below {MIN_BACKEND_SHARE} in {SHARE_ATTEMPTS} attempts; other processes use the disk")
                out.append(r)
                logger.info(f"clients {c:3d} {name:12s} hit {100 * r['hit_rate']:5.1f}% audits {r['audits']} rereads {r['vector_rereads']} k {km}  {r['qps']:7.1f} QPS  "
                            f"mean {r['mean_ms']:.1f} ms  p50 {r['p50_ms']:.1f}  p99 {r['p99_ms']:.1f}  cache util {r['cache_util']:.2f} "
                            f"(W {r['cache_workers']})  disk {r['io']}")
        for _ in cprocs:
            creq.put(None)
        for _ in procs:
            jobs.put(None)
        for p_ in procs + cprocs:
            p_.join(timeout=120)
            if p_.is_alive():
                p_.terminate()
                p_.join()
    if flag:
        Path(flag).unlink(missing_ok=True)
    path = Path(a.out or RES / "throughput" / f"replay_{w.name}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    logger.info(f"wrote {path}")


if __name__ == "__main__":
    main()
