#!/usr/bin/env python3
"""LanceDB on S3 as the object-storage backend (12-02, Jialin: replaces S3 Vectors, whose recall could not be tuned).

Setup: LanceDB OSS (embedded library, this process) with its tables in the private bucket of lance_bucket.py, us-east-1 (this
machine's region). One table per database: columns id (int64) and vector (float32), the same vectors as the other backends (inner-
product workloads in the same Euclidean form), zero-padded to a multiple of 16 dimensions (100 -> 112, 769 -> 784; padding changes
no distance). Index: LanceDB's default index type (IVF_PQ) with its documented default compression, one 8-bit code per 16
dimensions (num_sub_vectors = dim / 16; the automatic choice is 1 sub-vector for dimensions that are not multiples of 16, which is
why the vectors are padded), default partition count and default caches. Only the search effort is tuned (nprobes, refine_factor),
by the rule used for DiskANN and pgvector: the cheapest setting (lowest mean single-client latency) with recall@10 >= 0.95.

Results return LanceDB's row id only (select ["_rowid"]); rows are written in id order, so id = first id of the row's fragment +
offset in it (checked when the table is loaded; saved in results/backends/lance/<index>/load.json).

  load     --index NAME --base NPY            write the table (resumable: a complete table is skipped)
  index    --index NAME                       build the IVF_PQ index
  probe    --workload W [--n 1000]            recall@10 and single-client latency over a grid of nprobes x refine_factor
  answers  --workload W --nprobes P --refine R [--threads T]
           every distinct request of the stream: its answer (limit 10, the tuned setting: what a client gets) and its deep list
           (limit R_w = ours' cache depth for the workload, refine_factor max(1, ceil(10 R / R_w)): ours' miss query, whose
           candidate pool is at least the answer's) -> results/backends/<w>-lance/lance.{npz,json}, keys answer_0.95 / deep_0.95
  latency  --workload W                       single-client latency after a warm-up, every 50th request (10 ms gap), of the answer
           query and of ours' miss query -> results/timing_v6/<w>-lance/backend_s50_lat.npy and backend_s50_lat_k<R_w>.npy

  AWS_PROFILE=lance TMPDIR=/dev/shm/lance-tmp /dev/shm/venv-lance/bin/python simulations/approximate_hits/lance/lance_backend.py ...
"""
import os
import sys
import json
import math
import time
import argparse
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from lance_bucket import BUCKET, REGION, PREFIX     # noqa: E402

RES = Path("simulations/approximate_hits/results")
INDEX = {"spacev-aker-0.6": "spacev", "spacev-aker-0.99": "spacev", "triviaqa-ip-0.6": "triviaqa", "triviaqa-ip-0.99": "triviaqa",
         "rc-diffusiondb": "laion", "medrag-ip-100k": "medrag"}
BASE = {"spacev": "datasets/aker/spacev-10m-f32.npy", "triviaqa": "datasets/aker/sphere-ip-10m.npy",
        "laion": "datasets/aker/rc-laion-10m.npy", "medrag": "datasets/aker/medrag-ip-docs.npy"}
DEPTH = {"spacev": 100, "triviaqa": 500, "laion": 128, "medrag": 128}    # ours' R in these cells (pg_v9 / final_v9 runs)
STREAM = "trace"


def padded(d):
    return int(math.ceil(d / 16) * 16)


def storage_options():
    if os.environ.get("LANCE_INSTANCE_ROLE") == "1":    # credentials from the instance role, refreshed by LanceDB itself
        return {"region": REGION}
    import boto3
    c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE", "lance")).get_credentials().get_frozen_credentials()
    o = {"aws_access_key_id": c.access_key, "aws_secret_access_key": c.secret_key, "region": REGION}
    if c.token:
        o["aws_session_token"] = c.token
    return o


def connect():
    """12-02: the index cache is sized to hold a table's whole index (MedRAG's IVF_PQ index is ~4.9 GB; LanceDB's default cache held
    ~4 GB, so MedRAG's probed partitions were read from S3 again on most queries): as DiskANN keeps its PQ codes in memory, only
    the full vectors (re-ranking) are read from S3 per query."""
    import lancedb
    gb = float(os.environ.get("LANCE_INDEX_CACHE_GB", "12"))
    s = lancedb.Session(index_cache_size_bytes=int(gb * 2 ** 30), metadata_cache_size_bytes=2 ** 30)
    return lancedb.connect(f"s3://{BUCKET}/{PREFIX}", storage_options=storage_options(), session=s)


def info_dir(index):
    d = RES / "backends" / "lance" / index
    d.mkdir(parents=True, exist_ok=True)
    return d


def id_map(tbl):
    """fragment id -> first database id of its rows (rows were written in id order)"""
    starts, s = {}, 0
    for f in sorted(tbl.to_lance().get_fragments(), key=lambda f: f.fragment_id):
        starts[f.fragment_id] = s
        s += f.count_rows()
    return starts, s


def to_ids(rowids, starts):
    r = np.asarray(rowids, np.uint64)
    frag, off = (r >> np.uint64(32)).astype(np.int64), (r & np.uint64(0xFFFFFFFF)).astype(np.int64)
    return np.asarray([starts[int(f)] for f in frag], np.int64) + off


def load(a):
    import pyarrow as pa
    db = connect()
    x = np.load(a.base, mmap_mode="r")
    n, d = x.shape
    D = padded(d)
    name = a.table or a.index
    if name in db.table_names():
        tbl = db.open_table(name)
        if tbl.count_rows() == n:
            print(f"{name}: complete ({n} rows)", flush=True)
            return
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("vector", pa.list_(pa.float32(), D))])
    B = 131072
    t0 = time.time()

    def batches():
        for lo in range(0, n, B):
            hi = min(n, lo + B)
            v = np.zeros((hi - lo, D), np.float32)
            v[:, :d] = x[lo:hi]
            yield pa.RecordBatch.from_arrays([pa.array(np.arange(lo, hi, dtype=np.int64)),
                                              pa.FixedSizeListArray.from_arrays(pa.array(v.ravel()), D)], schema=schema)
            if (lo // B) % 20 == 0:
                print(f"{time.strftime('%H:%M:%S')} {a.index}: {hi} / {n} rows ({hi / max(time.time() - t0, 1):.0f}/s)", flush=True)

    tbl = db.create_table(name, data=pa.RecordBatchReader.from_batches(schema, batches()), mode="overwrite")
    starts, total = id_map(tbl)
    # check the id mapping on a few rows
    sample = np.random.default_rng(0).choice(n, 20, replace=False)
    got = tbl.to_lance().take(sample.tolist(), columns=["id", "_rowid"]).to_pydict()
    ok = total == n and np.array_equal(to_ids(got["_rowid"], starts), np.asarray(got["id"]))
    info = {"bucket": BUCKET, "region": REGION, "uri": f"s3://{BUCKET}/{PREFIX}/{name}.lance", "base": a.base, "n": int(n),
            "dimension": int(d), "padded_dimension": int(D), "fragments": len(starts), "load_s": time.time() - t0,
            "id_map_ok": bool(ok), "complete": bool(total == n)}
    (info_dir(name) / "load.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)
    sys.exit(0 if ok else 1)


def index(a):
    from lancedb.index import IvfPq
    name = a.table or a.index
    tbl = connect().open_table(name)
    D = tbl.schema.field("vector").type.list_size
    nsv = a.num_sub_vectors or D // 16
    t0 = time.time()
    tbl.create_index("vector", config=IvfPq(distance_type="l2", num_sub_vectors=nsv), replace=True)
    idx = tbl.list_indices()[0]
    st = tbl.index_stats(idx.name)
    ist = tbl.to_lance().stats.index_stats(idx.name)
    info = {"index_type": str(idx.index_type), "num_sub_vectors": nsv, "build_s": time.time() - t0,
            "stats": {k: getattr(st, k) for k in dir(st) if not k.startswith("_") and not callable(getattr(st, k))},
            "num_partitions": [i.get("num_partitions") for i in ist.get("indices", [])]}
    info = json.loads(json.dumps(info, default=str))
    (info_dir(name) / "index.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


class Backend:
    def __init__(self, table):
        self.tbl = connect().open_table(table)
        self.D = self.tbl.schema.field("vector").type.list_size
        self.starts, self.n = id_map(self.tbl)

    def vec(self, q):
        v = np.zeros(self.D, np.float32)
        v[:len(q)] = q
        return v

    def search(self, q, k, nprobes, refine):
        s = self.tbl.search(self.vec(q)).distance_type("l2").nprobes(int(nprobes)).select(["_rowid", "_distance"]).limit(int(k))
        if refine:
            s = s.refine_factor(int(refine))
        r = s.to_arrow()
        return to_ids(r.column("_rowid").to_numpy(), self.starts)


def recall(truth, ids, k):
    return float(np.mean([len(set(np.asarray(t[:k]).tolist()) & set(np.asarray(a[:k]).tolist())) / k for t, a in zip(truth, ids)]))


def prep_of(w):
    prep = RES / "online" / w
    q = np.load(prep / "q.npy", mmap_mode="r")
    stream = np.asarray(np.load(prep / "streams.npz")[STREAM], dtype=np.int64)
    truth = np.load(prep / "top500.npy", mmap_mode="r")
    return q, stream, truth


def deep_refine(refine, depth):
    """ours' miss query (limit = its cache depth): a candidate pool at least the answer query's (10 x refine)"""
    return max(1, math.ceil(10 * refine / depth))


def answers(a):
    """--ladder P:R,P:R,...: settings in order of measured latency (probe); the answer pass runs on every distinct request with the
    first setting, and moves to the next while the recall@10 of the whole set is below 0.95 (the probe sample's estimate can be off
    by a few thousandths); the deep pass then uses the chosen setting."""
    q, stream, truth = prep_of(a.workload)
    table = a.table or INDEX[a.workload]
    be = Backend(table)
    Rw = DEPTH[INDEX[a.workload]]
    distinct = np.unique(stream)
    # rows of requests outside the stream are never asked for: the exact lists stand in for them
    ans = np.ascontiguousarray(np.asarray(truth[:, :10]), dtype=np.int64)
    deep = np.ascontiguousarray(np.asarray(truth[:, :Rw]), dtype=np.int64)
    short = [0]
    lock = threading.Lock()
    ladder = [tuple(int(v) for v in s.split(":")) for s in a.ladder.split(",")] if a.ladder else [(a.nprobes, a.refine)]

    def run(fn, label):
        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(a.threads) as ex:
            for f in as_completed([ex.submit(fn, i) for i in distinct]):
                f.result()
                done += 1
                if done % 5000 == 0:
                    print(f"{time.strftime('%H:%M:%S')} {a.workload} {label}: {done} / {len(distinct)} "
                          f"({done / (time.time() - t0):.1f}/s)", flush=True)
        return time.time() - t0

    tried, t_ans = [], 0.0
    for P, R in ladder:
        def one(i, P=P, R=R):
            r1 = be.search(q[i], 10, P, R)
            ans[i, :len(r1)] = r1
            if len(r1) < 10:
                with lock:
                    short[0] += 1
        t_ans += run(one, f"answers nprobes {P} refine {R}")
        r10 = recall(truth[distinct], ans[distinct], 10)
        tried.append({"nprobes": P, "refine_factor": R, "recall_answer_at_k": r10})
        print(f"nprobes {P} refine {R}: recall@10 {r10:.4f} over {len(distinct)} requests", flush=True)
        if r10 >= 0.95:
            break
    fd = deep_refine(R, Rw)

    def deep_one(i):
        r2 = be.search(q[i], Rw, P, fd)
        deep[i, :len(r2)] = r2
        if len(r2) < Rw:
            with lock:
                short[0] += 1
    t_deep = run(deep_one, f"deep lists (limit {Rw}, refine {fd})")
    rd = recall(truth[distinct], deep[distinct], Rw)
    agree = recall(ans[distinct], deep[distinct], 10)          # the miss query's first 10 vs the answer
    out = RES / "backends" / f"{a.workload}-lance"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "lance.npz", **{"answer_0.95": ans.astype(np.int32), "deep_0.95": deep.astype(np.int32)})
    info = {"table": table, "uri": f"s3://{BUCKET}/{PREFIX}/{table}.lance", "workload": a.workload, "distinct": int(len(distinct)),
            "nprobes": P, "refine_factor": R, "deep": Rw, "deep_refine_factor": fd, "short_results": short[0], "ladder_tried": tried,
            "answer_s": t_ans, "deep_s": t_deep, "threads": a.threads, "miss_query_first10_vs_answer": agree,
            "index_cache_gb": float(os.environ.get("LANCE_INDEX_CACHE_GB", "12")),
            "index": json.loads((info_dir(table) / "index.json").read_text()),
            "targets": {"0.95": {"nprobes": P, "refine_factor": R, "recall_answer_at_k": tried[-1]["recall_answer_at_k"],
                                 f"recall_deep_at_{Rw}": rd}}}
    (out / "lance.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def latency(a):
    q, stream, truth = prep_of(a.workload)
    info_f = RES / "backends" / f"{a.workload}-lance" / "lance.json"
    info = json.loads(info_f.read_text())
    be = Backend(info["table"])
    P, R, Rw, fd = info["nprobes"], info["refine_factor"], info["deep"], info["deep_refine_factor"]
    warm = min(20000, len(stream) // 5)
    req = stream[warm:]
    timed = req[np.arange(len(req)) % 50 == 0]
    t0 = time.time()
    for i in stream[max(0, warm - a.warm):warm]:      # the index cache fills during the stream's warm-up
        be.search(q[i], 10, P, R)
    print(f"warm-up {a.warm} queries {time.time() - t0:.0f} s", flush=True)
    res = {}
    lt = RES / "timing_v6" / f"{a.workload}-lance"
    lt.mkdir(parents=True, exist_ok=True)
    for k, f in ((10, R), (Rw, fd)):
        lat = []
        for i in timed:
            time.sleep(0.01)
            t1 = time.perf_counter()
            be.search(q[i], k, P, f)
            lat.append(time.perf_counter() - t1)
        lat = np.asarray(lat)
        res[str(k)] = {"mean_ms": float(lat.mean() * 1e3), "p50_ms": float(np.percentile(lat, 50) * 1e3),
                       "p99_ms": float(np.percentile(lat, 99) * 1e3), "n": int(len(lat)), "refine_factor": f}
        # limit 10: what a miss costs a cache that keeps only the answer (Aker, QVCache, no cache); limit Rw: ours' miss query
        np.save(lt / ("backend_s50_lat.npy" if k == 10 else f"backend_s50_lat_k{k}.npy"), lat)
        print(f"{a.workload} latency limit {k}: {res[str(k)]}", flush=True)
    info["latency"] = res
    info_f.write_text(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["load", "index", "probe", "answers", "latency"])
    ap.add_argument("--index", help="database (spacev, triviaqa, laion, medrag)")
    ap.add_argument("--table", help="table name if not the database's (index variants)")
    ap.add_argument("--base")
    ap.add_argument("--num-sub-vectors", type=int, default=0, help="IVF_PQ sub-vectors (default: padded dimension / 16)")
    ap.add_argument("--workload")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--warm", type=int, default=1000)
    ap.add_argument("--nprobes-grid", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--refine-grid", type=int, nargs="+", default=[0, 5, 10, 20, 40])
    ap.add_argument("--nprobes", type=int)
    ap.add_argument("--refine", type=int)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--ladder", help="answers: P:R,P:R,... settings tried in order until recall@10 >= 0.95 on all requests")
    a = ap.parse_args()
    if a.phase == "load":
        a.base = a.base or BASE[a.index]
        load(a)
    elif a.phase == "index":
        index(a)
    elif a.phase == "probe":
        probe(a)
    elif a.phase == "answers":
        answers(a)
    else:
        latency(a)


def probe(a):
    q, stream, truth = prep_of(a.workload)
    table = a.table or INDEX[a.workload]
    be = Backend(table)
    rng = np.random.default_rng(1)
    distinct = np.unique(stream)
    warm = rng.choice(distinct, a.warm, replace=False)
    sample = rng.choice(np.setdiff1d(distinct, warm), a.n, replace=False)
    t0 = time.time()
    for i in warm:                                    # fill the index cache (partitions are read from S3 once)
        be.search(q[i], 10, max(a.nprobes_grid), max(a.refine_grid))
    print(f"warm-up {a.warm} queries {time.time() - t0:.0f} s", flush=True)
    out = []
    for npb in a.nprobes_grid:
        for rf in a.refine_grid:
            lat, ids = [], []
            for i in sample:
                t1 = time.perf_counter()
                ids.append(be.search(q[i], 10, npb, rf))
                lat.append(time.perf_counter() - t1)
            lat = np.asarray(lat) * 1e3
            r = {"nprobes": npb, "refine_factor": rf, "recall_at_10": recall(truth[sample], ids, 10),
                 "mean_ms": float(lat.mean()), "p50_ms": float(np.median(lat)), "p99_ms": float(np.percentile(lat, 99))}
            out.append(r)
            print(json.dumps(r), flush=True)
    d = RES / "backends" / f"{a.workload}-lance"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"probe_{table}.json").write_text(json.dumps({"table": table, "n": a.n, "warm": a.warm, "grid": out}, indent=1))


if __name__ == "__main__":
    main()
