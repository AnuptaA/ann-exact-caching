#!/usr/bin/env python3
"""Amazon S3 Vectors as the backend (12-01): probe, answers and latency for one workload (its index loaded by s3v_load.py).

  probe     after a warm-up, single-client latency of QueryVectors at topK 10 / 100 / 500 (topK > 100 is paged: 100 results per
            response, nextToken) and recall@10 / @100 against the exact ranking, on a sample of the stream's requests
  answers   every distinct request of the stream: its answer (topK 10, what a miss returns to the client) and its deep list (topK
            --k-deep, what ours asks for on a miss) -> results/backends/<workload>-s3v/{s3v.npz, s3v.json} with keys answer_s3 /
            deep_s3 (online_sim --backend-file ... --backend-target s3); --threads concurrent queries
  latency   single-client latency at topK 10 of every 50th request after the warm-up (the other backends' protocol, 10 ms gap)
            -> results/timing_v6/<workload>-s3v/backend_s50_lat.npy, and at topK --k-deep (reported)

  AWS_PROFILE=s3v .venv/bin/python simulations/approximate_hits/s3v/s3v_query.py probe --workload spacev-aker-0.99
"""

import sys
import json
import time
import argparse
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from s3v_load import client, BUCKET            # noqa: E402

RES = Path("simulations/approximate_hits/results")
INDEX = {"spacev-aker-0.6": "spacev", "spacev-aker-0.99": "spacev", "triviaqa-ip-0.6": "triviaqa", "triviaqa-ip-0.99": "triviaqa",
         "rc-diffusiondb": "laion", "medrag-ip-100k": "medrag"}
STREAM = "trace"


def query(c, index, x, k):
    """ids of the top-k (paged above 100 results, if the service pages: on 12-01 a vector query returned at most 100 results and no
    nextToken), the number of API calls. A failed call is retried (5 times, 1 s apart) on top of botocore's own retries."""
    out, tok, calls = [], None, 0
    while True:
        kw = dict(vectorBucketName=BUCKET, indexName=index, queryVector={"float32": x}, topK=int(k))
        if tok:
            kw["nextToken"] = tok
        for attempt in range(6):
            try:
                r = c.query_vectors(**kw)
                break
            except Exception as e:                # noqa: BLE001 (throttling past botocore's retries, expired signature, network)
                if attempt == 5:
                    raise
                print(f"query retry {attempt + 1}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                time.sleep(1.0 + attempt)
        calls += 1
        out += [int(v["key"]) for v in r["vectors"]]
        tok = r.get("nextToken")
        if not tok or len(out) >= k:
            return out[:k], calls


def recall(truth, ids, k):
    return float(np.mean([len(set(t[:k].tolist()) & set(a[:k])) / k for t, a in zip(truth, ids)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["probe", "answers", "latency"])
    ap.add_argument("--workload", required=True)
    ap.add_argument("--k-deep", type=int, default=100)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    prep = RES / "online" / a.workload
    index = INDEX[a.workload]
    q = np.load(prep / "q.npy", mmap_mode="r")
    stream = np.asarray(np.load(prep / "streams.npz")[STREAM], dtype=np.int64)
    truth = np.load(prep / "top500.npy", mmap_mode="r")
    warm = min(20000, len(stream) // 5)
    c = client(pool=max(8, a.threads + 4))
    vec = lambda i: np.asarray(q[i], np.float32).tolist()
    out = RES / "backends" / f"{a.workload}-s3v"
    out.mkdir(parents=True, exist_ok=True)
    if a.phase == "probe":
        rng = np.random.default_rng(1)
        sample = rng.choice(np.unique(stream), a.n, replace=False)
        for i in sample[:50]:                    # warm-up
            query(c, index, vec(i), 10)
        res = {}
        for k in (10, 100, 500):
            lat, ids, calls = [], [], 0
            for i in sample:
                t0 = time.perf_counter()
                r, cl = query(c, index, vec(i), k)
                lat.append(time.perf_counter() - t0)
                ids.append(r)
                calls += cl
            lat = np.asarray(lat) * 1e3
            res[k] = {"mean_ms": float(lat.mean()), "p50_ms": float(np.percentile(lat, 50)), "p99_ms": float(np.percentile(lat, 99)),
                      "calls_per_query": calls / len(sample), f"recall_at_{min(k, 100)}": recall(np.asarray(truth[sample]), ids, min(k, 100)),
                      "recall_at_10": recall(np.asarray(truth[sample]), ids, 10)}
            print(f"{a.workload} topK {k}: {res[k]}", flush=True)
        (out / "probe.json").write_text(json.dumps({"index": index, "n": int(a.n), "res": res}, indent=1))
        return
    if a.phase == "answers":
        distinct = np.unique(stream)
        # rows of requests outside the stream are never asked for: the exact lists stand in for them
        ans = np.ascontiguousarray(np.asarray(truth[:, :10]), dtype=np.int64)
        deep = np.ascontiguousarray(np.asarray(truth[:, :a.k_deep]), dtype=np.int64)
        calls = [0]
        lock = threading.Lock()
        t0 = time.time()

        def one(i):
            x = vec(i)
            r1, c1 = query(c, index, x, 10)
            r2, c2 = query(c, index, x, a.k_deep)
            ans[i, :len(r1)] = r1
            deep[i, :len(r2)] = r2
            with lock:
                calls[0] += c1 + c2

        done = 0
        from concurrent.futures import as_completed
        with ThreadPoolExecutor(a.threads) as ex:
            for f in as_completed([ex.submit(one, i) for i in distinct]):
                f.result()
                done += 1
                if done % 5000 == 0:
                    print(f"{time.strftime('%H:%M:%S')} {a.workload}: {done} / {len(distinct)} ({done / (time.time() - t0):.0f}/s)", flush=True)
        r10 = recall(np.asarray(truth[distinct]), ans[distinct], 10)
        rd = recall(np.asarray(truth[distinct]), deep[distinct], min(a.k_deep, 100))
        np.savez(out / "s3v.npz", answer_s3=ans.astype(np.int32), deep_s3=deep.astype(np.int32))
        info = {"index": index, "bucket": BUCKET, "workload": a.workload, "k_deep": a.k_deep, "distinct": int(len(distinct)),
                "api_calls": calls[0], "answer_s": time.time() - t0,
                "targets": {"s3": {"effort": 0, "recall_answer_at_k": r10, f"recall_deep_at_{min(a.k_deep, 100)}": rd}}}
        (out / "s3v.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info), flush=True)
        return
    # latency
    req = stream[warm:]
    timed = req[np.arange(len(req)) % 50 == 0]
    for i in stream[max(0, warm - 100):warm]:
        query(c, index, vec(i), 10)
    res = {}
    for k in (10, a.k_deep):
        lat = []
        for i in timed:
            time.sleep(0.01)
            t0 = time.perf_counter()
            query(c, index, vec(i), k)
            lat.append(time.perf_counter() - t0)
        lat = np.asarray(lat)
        res[str(k)] = {"mean_ms": float(lat.mean() * 1e3), "p50_ms": float(np.percentile(lat, 50) * 1e3),
                       "p99_ms": float(np.percentile(lat, 99) * 1e3), "n": int(len(lat))}
        lt = RES / "timing_v6" / f"{a.workload}-s3v"
        lt.mkdir(parents=True, exist_ok=True)
        # topK 10: what a miss of a cache that keeps only the answer costs (Aker, QVCache, no cache); topK --k-deep: what a miss of
        # ours costs (it asks for its deep list), composed into ours' timed runs
        np.save(lt / ("backend_s50_lat.npy" if k == 10 else f"backend_s50_lat_k{k}.npy"), lat)
        print(f"{a.workload} latency topK {k}: {res[str(k)]}", flush=True)
    info = json.loads((out / "s3v.json").read_text()) if (out / "s3v.json").exists() else {}
    info["latency"] = res
    (out / "s3v.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
