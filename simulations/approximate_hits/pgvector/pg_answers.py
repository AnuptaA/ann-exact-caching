#!/usr/bin/env python3
"""pgvector's answers for a workload (11-28), in the format online_sim.py --backend-file reads (the DiskANN backends' answers_chunked.py
format): results/backends/<w>/pgvector.npz with answer_<t> [n, 20] (the top-20 at the tuned search effort) and deep_<t> [n, 500] (the
top-500 at hnsw.ef_search 500), one row per query of the prep's q.npy, plus pgvector.json.

The search effort is tuned as for DiskANN (backends/<w>/choice.json: target recall 0.95 at k = 10, measured over the workload's
requests): the smallest hnsw.ef_search on a ladder whose recall@10 over a sample of requests after the warm-up reaches the target.
Searches run on --workers parallel connections (answers only; latencies are measured separately on a quiet machine).

  .venv-pg/bin/python simulations/approximate_hits/pgvector/pg_answers.py --prep simulations/approximate_hits/results/online/spacev-aker-0.6 \
      --table spacev --workers 24
"""
import os
import json
import time
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
import psycopg

PGV = Path(os.environ.get("PGV", "/data/pgv"))
RES = Path("simulations/approximate_hits/results")
LADDER = (10, 16, 20, 24, 32, 40, 48, 64, 80, 100, 128, 160, 200, 256, 320, 400, 500, 640, 800, 1000)
_G = {}


def lit(v):
    return "[" + ",".join("%.9g" % x for x in v.tolist()) + "]"


def init(qfile, table, ef, limit):
    _G["q"] = np.load(qfile, mmap_mode="r")
    _G["c"] = c = psycopg.connect(host=str(PGV / "sock"), user="postgres", dbname="postgres", autocommit=True)
    c.execute("SET enable_seqscan = off")
    c.execute("SET max_parallel_workers_per_gather = 0")
    c.execute(f"SET hnsw.ef_search = {int(ef)}")
    _G["sql"] = f"SELECT id FROM {table} ORDER BY embedding <-> %s::vector LIMIT {int(limit)}"
    _G["limit"] = limit


def search(rows):
    out = np.full((len(rows), _G["limit"]), -1, np.int32)
    q, c, sql = _G["q"], _G["c"], _G["sql"]
    for i, r in enumerate(rows):
        ids = [x[0] for x in c.execute(sql, (lit(np.asarray(q[r], np.float32)),), prepare=True).fetchall()]
        out[i, :len(ids)] = ids
    return out


def run(qfile, table, ef, limit, rows, workers, chunk=256):
    parts = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    with mp.get_context("fork").Pool(workers, initializer=init, initargs=(qfile, table, ef, limit)) as pool:
        res = pool.map(search, parts, chunksize=1)
    return np.concatenate(res) if res else np.empty((0, limit), np.int32)


def recall(ans, truth, k=10):
    return float(np.mean([len(set(a[:k]) & set(t[:k])) / k for a, t in zip(ans, truth)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--target", default="0.95")
    ap.add_argument("--stream", default="trace")
    ap.add_argument("--warmup", type=int, default=20000)
    ap.add_argument("--n-tune", type=int, default=4000, help="requests (after the warm-up) the effort is tuned on")
    ap.add_argument("--answer-depth", type=int, default=20)
    ap.add_argument("--deep", type=int, default=500)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--ladder-from", type=int, default=0,
                    help="11-29: start the ladder at this ef_search (a rerun whose ladder is known: TriviaQA 0.6 -> 1000, log of 11-28 23:14)")
    a = ap.parse_args()
    prep = Path(a.prep)
    w = prep.name
    qfile = str(prep / "q.npy")
    n = np.load(qfile, mmap_mode="r").shape[0]
    stream = np.load(prep / "streams.npz")[a.stream]
    tf = prep / "topU1000.npy"
    truth = np.load(tf if tf.exists() else prep / "top500.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    pos = np.sort(rng.choice(np.arange(a.warmup, len(stream)), min(a.n_tune, len(stream) - a.warmup), replace=False))
    req = stream[pos].astype(np.int64)
    uq, inv = np.unique(req, return_inverse=True)
    T = float(a.target)
    ladder, chosen = [], None
    for ef in [x for x in LADDER if x >= a.ladder_from]:
        t0 = time.time()
        ans = run(qfile, a.table, ef, 10, uq, a.workers)[inv]
        r = recall(ans, truth[req])
        ladder.append({"ef_search": ef, "recall_at_10": r, "s": time.time() - t0})
        print(f"{time.strftime('%H:%M:%S')} {w} ef_search {ef}: recall@10 {r:.4f} over {len(req)} requests", flush=True)
        if r >= T:
            chosen = ef
            break
    if chosen is None:
        # 11-28: TriviaQA (SPHERE-IP, m 32 / ef_construction 256) reaches only ~0.93 at pgvector's largest ef_search (1000): use the
        # largest and record that the target was not met (the cache's promise is relative to the backend's answers either way)
        chosen = LADDER[-1]
        print(f"no ef_search on the ladder reaches {T}: using {chosen} (recall {ladder[-1]['recall_at_10']:.4f})", flush=True)
    all_rows = np.arange(n)
    t0 = time.time()
    answer = run(qfile, a.table, max(chosen, a.answer_depth), a.answer_depth, all_rows, a.workers)
    t_ans = time.time() - t0
    # the first 10 of a LIMIT-20 search at ef >= 20 can differ from the tuned LIMIT-10 search when the tuned ef < 20; record both recalls
    rec_answer = recall(answer[stream[a.warmup:]], truth[stream[a.warmup:]])
    t0 = time.time()
    deep = run(qfile, a.table, max(a.deep, chosen), a.deep, all_rows, a.workers)
    t_deep = time.time() - t0
    rec_deep_k = recall(deep[stream[a.warmup:]], truth[stream[a.warmup:]])
    out = RES / "backends" / w
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "pgvector.npz", **{f"answer_{a.target}": answer, f"deep_{a.target}": deep})
    info = {"target_met": bool(ladder[-1]["recall_at_10"] >= T), "index": "pgvector-hnsw", "table": a.table, "pg": json.loads((RES / "backends" / "pgvector" / f"{a.table}.json").read_text()),
            "target": T, "ef_search": chosen, "ladder": ladder, "answer_depth": a.answer_depth,
            "answer_ef_search": max(chosen, a.answer_depth), "deep": a.deep, "deep_ef_search": max(a.deep, chosen),
            "recall_answer_at_k": rec_answer, "recall_deep_at_k": rec_deep_k, "answer_s": t_ans, "deep_s": t_deep,
            "workers": a.workers, "n_queries": int(n)}
    (out / "pgvector.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k not in ("ladder", "pg")}, indent=1))


if __name__ == "__main__":
    main()
