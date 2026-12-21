#!/usr/bin/env python3
"""Amazon S3 Vectors as a third backend (12-01, Jialin: vector search on object storage, the slowest common tier): load a workload's
database into an S3 Vectors index. One private vector bucket (default SSE-S3 encryption; S3 Vectors has no public access) in
us-east-1, the region of this machine; one index per database (euclidean distance on the same float32 vectors the other backends
use, so the exact neighbours are the same); keys = database ids as decimal strings, no metadata.

Load rate: an index takes at most 2,500 vectors/s and 1,000 PutVectors requests/s (500 vectors per request), so the loader runs
--procs processes x --threads threads of 500-vector PutVectors calls and lets botocore's adaptive retry mode back off on
throttling. Resumable: each process keeps a bitmap of the chunks it finished (results/backends/s3v/<index>/done_<p>.npy); a rerun
skips them (PutVectors overwrites a key, so a repeated chunk is harmless).

  AWS_PROFILE=s3v .venv/bin/python simulations/approximate_hits/s3v/s3v_load.py --index spacev --base datasets/aker/spacev-10m-f32.npy
"""
import os
import sys
import json
import time
import argparse
import threading
import multiprocessing as mp
from pathlib import Path

import numpy as np

RES = Path("simulations/approximate_hits/results")
BUCKET = os.environ.get("S3V_BUCKET") or sys.exit("set S3V_BUCKET to the bucket name")
REGION = os.environ.get("S3V_REGION", "us-east-1")
CHUNK = 500


def client(pool=32, mode="standard"):
    """12-01: retries in botocore's standard mode (exponential backoff, each attempt signed again). The adaptive mode's client-side
    rate limiter waits AFTER signing: queued queries then failed with 'Signature expired' (AccessDenied) after 5 minutes."""
    import boto3
    from botocore.config import Config
    return boto3.Session(profile_name=os.environ.get("AWS_PROFILE", "s3v")).client(
        "s3vectors", region_name=REGION, config=Config(retries={"max_attempts": 12, "mode": mode}, max_pool_connections=pool,
                                                     read_timeout=60, connect_timeout=20))


def ensure(index, dim):
    c = client()
    names = [b["vectorBucketName"] for b in c.list_vector_buckets()["vectorBuckets"]]
    if BUCKET not in names:
        try:
            c.create_vector_bucket(vectorBucketName=BUCKET)
            print(f"created vector bucket {BUCKET} in {REGION}", flush=True)
        except c.exceptions.ConflictException:
            pass
    idx = [i["indexName"] for i in c.list_indexes(vectorBucketName=BUCKET).get("indexes", [])]
    if index not in idx:
        try:
            c.create_index(vectorBucketName=BUCKET, indexName=index, dataType="float32", dimension=int(dim), distanceMetric="euclidean")
            print(f"created index {index} (dimension {dim}, euclidean)", flush=True)
        except c.exceptions.ConflictException:
            pass


def worker(p, procs, threads, base, n, index, out, rate):
    db = np.load(base, mmap_mode="r")
    chunks = np.arange(p, (n + CHUNK - 1) // CHUNK, procs)
    df = out / f"done_{p}.npy"
    done = np.load(df) if df.exists() else np.zeros(len(chunks), bool)
    todo = list(np.flatnonzero(~done))
    c = client(pool=threads * 2)
    lock = threading.Lock()
    last = [time.time()]
    t_next = [time.time()]
    gap = CHUNK / rate                       # this process's share of the index's 2,500 vectors/s

    def put(j):
        ch = int(chunks[j])
        lo, hi = ch * CHUNK, min(n, (ch + 1) * CHUNK)
        rows = np.asarray(db[lo:hi], dtype=np.float32)
        vecs = [{"key": str(lo + i), "data": {"float32": rows[i].tolist()}} for i in range(hi - lo)]
        with lock:                           # pace the requests (adaptive retries absorb what is left)
            now = time.time()
            wait = t_next[0] - now
            t_next[0] = max(now, t_next[0]) + gap
        if wait > 0:
            time.sleep(wait)
        c.put_vectors(vectorBucketName=BUCKET, indexName=index, vectors=vecs)
        with lock:
            done[j] = True
            if time.time() - last[0] > 30:
                save(df, done)
                last[0] = time.time()

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(put, todo))
    save(df, done)


def save(f, a):
    """atomic: the main process reads these files while the workers write them (12-01: a half-written file crashed its count)"""
    tmp = f.with_name(f"tmp_{os.getpid()}_{f.name}")
    np.save(tmp, a)
    os.replace(tmp, f)


def count(out):
    n = 0
    for f in out.glob("done_*.npy"):
        try:
            n += int(np.load(f).sum())
        except (ValueError, OSError, EOFError):
            pass
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rate", type=float, default=2300.0, help="vectors per second for the whole index (limit 2,500)")
    a = ap.parse_args()
    db = np.load(a.base, mmap_mode="r")
    n, dim = db.shape
    out = RES / "backends" / "s3v" / a.index
    out.mkdir(parents=True, exist_ok=True)
    ensure(a.index, dim)
    t0 = time.time()
    ps = [mp.Process(target=worker, args=(p, a.procs, a.threads, a.base, n, a.index, out, a.rate / a.procs)) for p in range(a.procs)]
    for p in ps:
        p.start()
    while any(p.is_alive() for p in ps):
        time.sleep(60)
        dn = count(out)
        el = time.time() - t0
        print(f"{time.strftime('%H:%M:%S')} {a.index}: {dn * CHUNK} / {n} vectors ({dn * CHUNK / max(el, 1):.0f}/s)", flush=True)
    for p in ps:
        p.join()
    total = count(out)
    nch = (n + CHUNK - 1) // CHUNK
    info = {"bucket": BUCKET, "region": REGION, "index": a.index, "base": a.base, "n": int(n), "dimension": int(dim),
            "chunks_done": total, "chunks": nch, "complete": total == nch, "load_s": time.time() - t0,
            "codes": [p.exitcode for p in ps]}
    (out / "load.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)
    sys.exit(0 if info["complete"] else 1)


if __name__ == "__main__":
    main()
