#!/usr/bin/env python3
"""pgvector-alone latency per request (11-28), the pgvector counterpart of eval_timing_backend.py's DiskANN-alone arm: every
--sample-every-th request after the warm-up (by stream position, the requests the timed cache runs charge), one query at a time on one
connection, --gap-ms between queries, at the tuned hnsw.ef_search (backends/<w>/pgvector.json). Run with pg_container.sh MODE=serve
(the Aker paper's memory-constrained deployment) on a quiet machine (or under /tmp/mx/quiet_tp.sh, which pauses the other jobs). Also times the deeper searches a cache issues on a miss
(--deep-k: ours' admission list, LIMIT k at ef_search max(tuned, k)).

11-29: --evict drops the table's files from the host page cache first (a memory-limited container would otherwise read pages that
earlier containers cached, for free); --n-max N --spread times N requests spread over the stream (the disk-bound deployments: seconds
per search); the disk reads while timing are counted for the whole host and for the container (res["limit10"]["io"]): with the
other disk users paused (/tmp/mx/quiet_disk.sh), the container issues ~all of them.

-> results/timing_pg/<w>/backend_s<every>_lat.npy (seconds, LIMIT 10) and backend_s<every>_deep<k>_lat.npy, plus backend_s<every>.json

  .venv-pg/bin/python simulations/approximate_hits/pgvector/pg_latency.py --prep simulations/approximate_hits/results/online/spacev-aker-0.6 \
      --table spacev --deep-k 100
"""
import os
import json
import time
import argparse
from pathlib import Path

import numpy as np
import psycopg

PGV = Path(os.environ.get("PGV", "/data/pgv"))
RES = Path("simulations/approximate_hits/results")


def lit(v):
    return "[" + ",".join("%.9g" % x for x in v.tolist()) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--stream", default="trace")
    ap.add_argument("--warmup", type=int, default=20000)
    ap.add_argument("--sample-every", type=int, default=50)
    ap.add_argument("--gap-ms", type=float, default=10.0)
    ap.add_argument("--warm", type=int, default=2000, help="untimed requests first (the warm-up's queries: fills the OS cache)")
    ap.add_argument("--deep-k", type=int, nargs="*", default=[100])
    ap.add_argument("--out-root", default="timing_pg", help="11-28: results/<out-root>/<w>/ (another pgvector configuration)")
    ap.add_argument("--prewarm", action="store_true", help="11-28: load the table's HNSW index into shared buffers first (pg_prewarm)")
    ap.add_argument("--prewarm-heap", action="store_true",
                    help="11-29: also read the table itself into the OS page cache (pg_prewarm 'read'): with no memory limit, a server "
                         "that has run a while holds the rows it returns in memory too")
    ap.add_argument("--prewarm-index-os", action="store_true",
                    help="11-29: read the HNSW index into the OS page cache (pg_prewarm 'read'; SPACEV in the 16 GB container, where "
                         "table and index fit: the steady state without thousands of slow warm-up searches)")
    ap.add_argument("--n-max", type=int, default=0, help="time only the first N sampled requests (0 = all)")
    ap.add_argument("--spread", action="store_true",
                    help="11-29: with --n-max, N sampled requests evenly spread over the stream instead of the first N")
    ap.add_argument("--evict", action="store_true",
                    help="11-29: drop the table's files from the host page cache first (pg_evict.py: a memory-limited container "
                         "would otherwise read pages cached by earlier containers for free)")
    ap.add_argument("--quiet-after-warm", action="store_true",
                    help="11-29: under quiet_tp.sh, pause the other jobs only after the warm-up (it just fills caches), for the timed part")
    ap.add_argument("--rewarm", type=int, default=20, help="with --quiet-after-warm: untimed searches after the pause starts")
    ap.add_argument("--warm-par", type=int, default=1, help="11-29: warm-up searches in parallel (connections)")
    ap.add_argument("--warm-read-gb", type=float, default=0.0,
                    help="11-29: end the warm-up once the container has read this many GB (0: the whole --warm list)")
    ap.add_argument("--plateau-window", type=int, default=0,
                    help="11-29: with --warm-read-gb, also require the reads per search to stop falling over two windows of this "
                         "many searches (a multiple of 50; 0: off)")
    ap.add_argument("--warm-max-gb", type=float, default=0.0, help="11-29: end the warm-up at this read volume regardless (0: none)")
    a = ap.parse_args()
    prep = Path(a.prep)
    w = prep.name
    info = json.loads((RES / "backends" / w / "pgvector.json").read_text())
    ef = int(info["ef_search"])
    q = np.load(prep / "q.npy", mmap_mode="r")
    stream = np.load(prep / "streams.npz")[a.stream]
    pos = np.arange(a.warmup, len(stream), a.sample_every)
    if a.n_max and a.n_max < len(pos):
        pos = pos[np.linspace(0, len(pos) - 1, a.n_max).round().astype(int)] if a.spread else pos[:a.n_max]
    out = RES / a.out_root / w
    out.mkdir(parents=True, exist_ok=True)
    c = psycopg.connect(host=str(PGV / "sock"), user="postgres", dbname="postgres", autocommit=True)
    c.execute("SET enable_seqscan = off")
    c.execute("SET max_parallel_workers_per_gather = 0")
    evicted = None
    if a.evict:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import pg_evict
        nbytes, files = pg_evict.evict_table(c, a.table)
        evicted = {"files": len(files), "gb": nbytes / 1e9}
        print(f"dropped {len(files)} files ({nbytes / 1e9:.1f} GB) of {a.table} from the host page cache", flush=True)
    if a.prewarm:
        c.execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm")
        t0 = time.time()
        nb = c.execute(f"SELECT pg_prewarm('{a.table}_hnsw')").fetchone()[0]
        print(f"prewarmed {nb} index blocks in {time.time() - t0:.0f} s", flush=True)
    if a.prewarm_heap or a.prewarm_index_os:
        c.execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm")
        for rel, on in ((f"{a.table}_hnsw", a.prewarm_index_os), (a.table, a.prewarm_heap)):
            if on:
                t0 = time.time()
                nb = c.execute(f"SELECT pg_prewarm('{rel}', 'read')").fetchone()[0]
                print(f"read {nb} blocks of {rel} into the OS page cache in {time.time() - t0:.0f} s", flush=True)
    if os.environ.get("QUIET_FLAG") and not a.quiet_after_warm:   # under /tmp/mx/quiet_tp.sh / quiet_disk.sh: the other jobs pause
        Path(os.environ["QUIET_FLAG"]).touch()                     # from now on (11-29: after the eviction and prewarm)
        time.sleep(12)
    res = {"workload": w, "table": a.table, "ef_search": ef, "sample_every": a.sample_every, "gap_ms": a.gap_ms, "n": int(len(pos)),
           "warm": a.warm, "n_max": a.n_max, "spread": a.spread, "evicted": evicted, "prewarm": a.prewarm, "prewarm_heap": a.prewarm_heap,
           "prewarm_index_os": a.prewarm_index_os, "cpus": sorted(os.sched_getaffinity(0)),
           "settings": {k: c.execute(f"SHOW {k}").fetchone()[0] for k in ("shared_buffers", "work_mem", "jit")}}
    io = IOCount()
    res["container"] = io.container_info()
    warm = stream[max(0, a.warmup - a.warm):a.warmup]
    for limit, e in [(10, ef)] + [(k, max(ef, k)) for k in a.deep_k]:
        c.execute(f"SET hnsw.ef_search = {e}")
        sql = f"SELECT id FROM {a.table} ORDER BY embedding <-> %s::vector LIMIT {limit}"
        wl = np.empty(len(warm))
        if a.warm_par > 1 or a.warm_read_gb > 0:
            wl, wrep = warm_parallel(a, sql, q, warm, e, io)
            res[f"warm_limit{limit}"] = wrep
            print(w, f"LIMIT {limit}: parallel warm-up {wrep}", flush=True)
        else:
            for j, qi in enumerate(warm):
                t0 = time.perf_counter()
                c.execute(sql, (lit(np.asarray(q[qi], np.float32)),), prepare=True).fetchall()
                wl[j] = time.perf_counter() - t0
        if len(wl):
            h = len(wl) // 2
            print(w, f"LIMIT {limit}: warm-up {len(wl)} queries, mean {1e3 * wl.mean():.1f} ms (first half {1e3 * wl[:h].mean():.1f}, "
                  f"second half {1e3 * wl[h:].mean():.1f})", flush=True)
        if a.quiet_after_warm and os.environ.get("QUIET_FLAG") and not Path(os.environ["QUIET_FLAG"]).exists():
            # 11-29: the warm-up only fills the caches (the OS page cache's content does not depend on other jobs' CPU use), so the
            # other jobs pause just for the timed part; --rewarm untimed searches first refill the CPU caches they used
            Path(os.environ["QUIET_FLAG"]).touch()
            time.sleep(12)
            for qi in warm[len(warm) - min(a.rewarm, len(warm)):]:
                c.execute(sql, (lit(np.asarray(q[qi], np.float32)),), prepare=True).fetchall()
        lat = np.empty(len(pos))
        t_start = time.time()
        io0 = io.read()
        for j, p in enumerate(pos):
            v = lit(np.asarray(q[stream[p]], np.float32))
            t0 = time.perf_counter()
            c.execute(sql, (v,), prepare=True).fetchall()
            lat[j] = time.perf_counter() - t0
            time.sleep(a.gap_ms / 1e3)
            if len(pos) <= 400 and (j + 1) % 50 == 0:
                print(f"  {j + 1} / {len(pos)}: mean {1e3 * lat[:j + 1].mean():.1f} ms ({time.time() - t_start:.0f} s)", flush=True)
        io_t = io.delta(io0)
        name = f"backend_s{a.sample_every}_lat.npy" if limit == 10 else f"backend_s{a.sample_every}_deep{limit}_lat.npy"
        np.save(out / name, lat)
        np.save(out / name.replace("_lat.npy", "_warm_lat.npy"), wl)
        h = len(lat) // 2
        res[f"limit{limit}"] = {"ef_search": e, "mean_ms": 1e3 * float(lat.mean()), "p50_ms": 1e3 * float(np.median(lat)),
                                "p99_ms": 1e3 * float(np.percentile(lat, 99)), "first_half_mean_ms": 1e3 * float(lat[:h].mean()),
                                "second_half_mean_ms": 1e3 * float(lat[h:].mean()),
                                "warm_mean_ms": 1e3 * float(wl.mean()) if len(wl) else None, "io": io_t, "file": str(out / name)}
        print(w, f"LIMIT {limit} ef_search {e}:", {k: round(v, 3) for k, v in res[f'limit{limit}'].items() if k.endswith('ms') and v is not None},
              "io", io_t, flush=True)
        if io_t and io_t["device_gb"] > 0.05 and io_t["container_share"] is not None and io_t["container_share"] < 0.9:
            print(f"WARNING: other processes issued {100 * (1 - io_t['container_share']):.0f}% of the disk's reads while timing", flush=True)
    if a.evict:
        res["resident_gb_end"] = pg_evict.resident_bytes(pg_evict.table_files(c, a.table)) / 1e9
    (out / f"backend_s{a.sample_every}.json").write_text(json.dumps(res, indent=1))


def warm_parallel(a, sql, q, warm, ef, io):
    """11-29: the warm-up with --warm-par connections at once (the disk serves parallel reads far faster than one at a time, so the
    container's page cache reaches its steady state sooner), in stream order. It ends when the warm list ends, or once the container
    has read --warm-read-gb (2x a 16 GB container's memory) AND the disk reads per search have stopped falling (--plateau-window W:
    the last W searches read at least 95% as much per search as the W before them; 11-29: LAION in the pg25 deployment was still
    getting faster through the timed part after a fixed 32 GB warm-up), or at --warm-max-gb. Returns the latencies (in completion
    order; they include the queueing of parallel reads) and a report with the reads per search of every window."""
    import threading
    lock = threading.Lock()
    nxt = [0]
    lats = []
    marks = [(0, 0.0)]            # (searches completed, GB read by the container), every 50 completions
    d0 = io.read()
    start = time.time()
    W = 50 * round(max(0, a.plateau_window) / 50)       # a multiple of the 50-search marks

    def read_gb():
        d = io.delta(d0)
        return (d["container_gb"] if d and d.get("container_gb") is not None else (d["device_gb"] if d else 0.0))

    def per_search(lo, hi):
        """GB per search between completion counts lo and hi (from the marks)"""
        m = dict(marks)
        return (m[hi] - m[lo]) / max(1, hi - lo)

    def done_reason():
        if a.warm_read_gb <= 0:
            return None
        g = read_gb()
        if a.warm_max_gb and g >= a.warm_max_gb:
            return "max_gb"
        if g < a.warm_read_gb:
            return None
        if W == 0:
            return "read_gb"
        n = marks[-1][0]
        if n >= 2 * W and n % 50 == 0 and per_search(n - W, n) >= 0.95 * per_search(n - 2 * W, n - W):
            return "plateau"
        return None

    stop = [None]

    def run():
        cc = psycopg.connect(host=str(PGV / "sock"), user="postgres", dbname="postgres", autocommit=True)
        cc.execute("SET enable_seqscan = off")
        cc.execute("SET max_parallel_workers_per_gather = 0")
        cc.execute(f"SET hnsw.ef_search = {ef}")
        while True:
            with lock:
                if stop[0] is None:
                    stop[0] = done_reason()
                if nxt[0] >= len(warm) or stop[0] is not None:
                    break
                j = nxt[0]
                nxt[0] += 1
            t0 = time.perf_counter()
            cc.execute(sql, (lit(np.asarray(q[warm[j]], np.float32)),), prepare=True).fetchall()
            dt = time.perf_counter() - t0
            with lock:
                lats.append(dt)
                if len(lats) % 50 == 0:
                    marks.append((len(lats), read_gb()))
        cc.close()

    ths = [threading.Thread(target=run, daemon=True) for _ in range(max(1, a.warm_par))]
    for t_ in ths:
        t_.start()
    for t_ in ths:
        t_.join()
    lats = np.asarray(lats)
    traj = [round(1e3 * per_search(marks[i][0], marks[i + 1][0]), 1) for i in range(0, len(marks) - 1)]
    rep = {"queries": int(len(lats)), "par": a.warm_par, "read_gb": round(read_gb(), 2), "s": round(time.time() - start, 1),
           "stopped_by": stop[0] or "list", "plateau_window": W,
           "mb_per_search_per_50": traj if len(traj) <= 120 else traj[::max(1, len(traj) // 120)],
           "mean_ms_first_tenth": round(1e3 * float(lats[:max(1, len(lats) // 10)].mean()), 1) if len(lats) else None,
           "mean_ms_last_tenth": round(1e3 * float(lats[-max(1, len(lats) // 10):].mean()), 1) if len(lats) else None}
    return lats, rep


class IOCount:
    """11-29: reads issued to the data disk while timing, by the whole host (/proc/diskstats) and by the pgvector container (its
    cgroup's io.stat): with other disk users paused, the container's share is ~1 (checked, not assumed)."""

    def __init__(self, dev="nvme0n1", name="pgv"):
        import subprocess
        self.dev, self.name = dev, name
        self.majmin = Path(f"/sys/block/{dev}/dev").read_text().strip() if Path(f"/sys/block/{dev}/dev").exists() else None
        try:
            cid = subprocess.run(["docker", "inspect", name, "--format", "{{.Id}}"], capture_output=True, text=True,
                                 check=True).stdout.strip()
            self.cg = Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/io.stat")
            if not self.cg.exists():
                self.cg = None
        except (OSError, subprocess.CalledProcessError):
            self.cg = None

    def container_info(self):
        """the container's cpuset and memory limit (bytes, 0 = none), as docker reports them"""
        import subprocess
        try:
            cpus, mem = subprocess.run(["docker", "inspect", self.name, "--format", "{{.HostConfig.CpusetCpus}} {{.HostConfig.Memory}}"],
                                       capture_output=True, text=True, check=True).stdout.split()
            return {"cpuset": cpus, "memory_limit": int(mem)}
        except (OSError, ValueError, subprocess.CalledProcessError):
            return None

    def read(self):
        dev = cont = None
        for l in open("/proc/diskstats"):
            f = l.split()
            if f[2] == self.dev:
                dev = (int(f[3]), int(f[5]) * 512)
        if self.cg is not None and self.majmin:
            for l in self.cg.read_text().splitlines():
                f = l.split()
                if f and f[0] == self.majmin:
                    # 11-29: a fresh container's line can lack fields (KeyError 'rios' at the first read): missing = 0
                    d = dict(x.split("=", 1) for x in f[1:] if "=" in x)
                    cont = (int(d.get("rios", 0)), int(d.get("rbytes", 0)))
            cont = cont or (0, 0)
        return dev, cont

    def delta(self, before):
        (d0, c0), (d1, c1) = before, self.read()
        if d0 is None or d1 is None:
            return None
        r = {"device_reads": d1[0] - d0[0], "device_gb": (d1[1] - d0[1]) / 1e9}
        if c0 is not None and c1 is not None:
            # share by bytes (request counts differ between the cgroup's and the device's accounting: merging)
            r.update(container_reads=c1[0] - c0[0], container_gb=(c1[1] - c0[1]) / 1e9,
                     container_share=(c1[1] - c0[1]) / (d1[1] - d0[1]) if d1[1] > d0[1] else None)
        else:
            r.update(container_reads=None, container_gb=None, container_share=None)
        return r


if __name__ == "__main__":
    main()
