#!/usr/bin/env python3
"""DiskANN backends for the dataset-scaling points (11-30: latency and throughput for scaling too). The scaling preps
(scale_prep.py / scale_big_prep.py: results/online/spacev-aker-<z>-n<N>) take the first N vectors of SPACEV1B (our 10M base is its
first 10M); each size gets the index and the backend procedure of the 10M point (results/backends/spacev10m, eval_real_backend.py):

  build    diskannpy disk index over the prefix, R 64, L 100, in-memory PQ of 32 x N / 1e9 GB (34 bytes per vector at 10M),
           written to --index-dir (build on /dev/shm, then copy to the data disk in a quiet window: no disk traffic during a replay)
  answers  per Zipf stream (each has its own query pool, as at 10M): the smallest search list (GRIDS of eval_real_backend.py, beam 32
           as at 10M) whose recall@10 over 5,000 sampled queries reaches 0.95, then every query's answer (20 ids) at that list and
           its 500-deep list at max(L, 500) -> results/backends/spacev-aker-<z>-n<N>/{diskann.json, diskann.npz, node_cache.json}
  latency  single-thread DiskANN latency at that list, every 50th request after each stream's warm-up, 10 ms gap, the SPACEV base
           node cache (12k nodes), on the index on the data disk -> results/timing_v6/spacev-aker-<z>-n<N>/backend_s50_lat.npy

  PYTHONPATH=. .venv-ann/bin/python simulations/approximate_hits/scale_backend.py build --n 30000000 --index-dir /dev/shm/spacev-n30000000
"""
import sys
import json
import time
import argparse
import logging
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)
RES = Path("simulations/approximate_hits/results")
HEADLINE_GRID = [64, 80, 96, 100, 128, 160, 200, 256, 320, 400, 512]
GRID = [10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 200, 256, 320, 400, 512, 640, 800, 1000]
BIG = Path("datasets/aker/spacev1b/spacev-100m-f32.npy")


def base(n):
    """the first n vectors of SPACEV1B as int8 (the values are integers)"""
    if n <= 10_000_000:
        from simulations.approximate_hits.run_e2e_oracle_trace import load_base
        return np.ascontiguousarray(load_base("spacev-aker-0.6")[:n])
    src = np.load(BIG, mmap_mode="r")
    out = np.empty((n, src.shape[1]), np.int8)
    for c0 in range(0, n, 5_000_000):
        out[c0:c0 + 5_000_000] = src[c0:min(n, c0 + 5_000_000)]
        logger.info(f"base {min(n, c0 + 5_000_000)} / {n}")
    return out


def recall(truth, ids, k):
    return float(np.mean([np.intersect1d(t[:k], a[:k]).size / k for t, a in zip(truth, ids)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build", "answers", "retune", "latency"])
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--build-gb", type=int, default=90, help="build memory limit of the disk index (GB)")
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--grid", type=int, nargs="+", default=None, help="retune: search lists to try, ascending")
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--nodes", type=int, default=None, help="base node cache for the latency (default: SPACEV's, node_cache.json)")
    a = ap.parse_args()
    out = RES / "backends" / f"spacev-n{a.n}"
    out.mkdir(parents=True, exist_ok=True)
    preps = [RES / "online" / f"spacev-aker-{z}-n{a.n}" for z in ("0.6", "0.99")]
    if a.phase == "build":
        import diskannpy
        d = Path(a.index_dir)
        d.mkdir(parents=True, exist_ok=True)
        db = base(a.n)
        t0 = time.time()
        diskannpy.build_disk_index(data=db, distance_metric="l2", index_directory=str(d), complexity=100, graph_degree=64,
                                   search_memory_maximum=32 * a.n / 1e9, build_memory_maximum=a.build_gb, num_threads=a.threads,
                                   pq_disk_bytes=0, index_prefix="ann")
        (out / "diskann_build.json").write_text(json.dumps({"n_db": a.n, "build_s": time.time() - t0, "built_in": str(d),
                                                            "R": 64, "L": 100, "pq_gb": 32 * a.n / 1e9}, indent=1))
        logger.info(f"built {d} in {time.time() - t0:.0f} s")
        return
    from simulations.approximate_hits.diskann_aio import open_disk_index
    nc = int(json.loads((RES / "backends" / "spacev-aker-0.6" / "node_cache.json").read_text())["chosen"]["nodes"])
    if a.phase == "retune":
        ix = open_disk_index(max_wait=3600, index_directory=a.index_dir, num_threads=a.threads, num_nodes_to_cache=0, index_prefix="ann")
        for p in preps:
            retune(a, p, ix)
        return
    if a.phase == "answers":
        ix = open_disk_index(max_wait=3600, index_directory=a.index_dir, num_threads=a.threads, num_nodes_to_cache=0, index_prefix="ann")
        for p in preps:                   # each Zipf stream has its own query pool (q.npy), as at 10M (backends/spacev-aker-<z>)
            answers(a, p, ix, nc)
        return
    # latency (index on the data disk: results/backends/spacev-n<N>/diskann), per stream at its own search list
    from simulations.approximate_hits.eval_timing import time_backend, summary
    nodes = a.nodes if a.nodes is not None else nc
    ix1 = open_disk_index(max_wait=3600, index_directory=a.index_dir, num_threads=32 if nodes else 2, num_nodes_to_cache=int(nodes),
                          cache_mechanism=1 if nodes else 0, index_prefix="ann")
    for p in preps:
        bo = RES / "backends" / p.name
        res = json.loads((bo / "diskann.json").read_text())
        L = int(res["targets"]["0.95"]["effort"])
        xs = np.load(p / "q.npy").astype(np.int8)
        stream = np.asarray(np.load(p / "streams.npz")["trace"], dtype=np.int64)
        warm = min(20000, len(stream) // 5)
        req = stream[warm:]
        timed = req[np.arange(len(req)) % 50 == 0]
        time_backend(ix1, np.ascontiguousarray(xs[stream[warm - 200:warm]]), 10, L, a.beam, 10.0)
        lat = time_backend(ix1, np.ascontiguousarray(xs[timed]), 10, L, a.beam, 10.0)
        lt = RES / "timing_v6" / p.name
        lt.mkdir(parents=True, exist_ok=True)
        np.save(lt / "backend_s50_lat.npy", lat)
        res["latency"] = {"node_cache": int(nodes), "L": L, **summary(lat), "n": int(len(lat))}
        (bo / "diskann.json").write_text(json.dumps(res, indent=1))
        logger.info(f"{p.name}: {summary(lat)}")


def request_sample(p):
    """(warm-up, 5,000 requests drawn with repeats from the stream after it, seed 3): workload_recall.py's sample."""
    stream = np.asarray(np.load(p / "streams.npz")["trace"], dtype=np.int64)
    warm = min(20000, len(stream) // 5)
    return warm, np.random.default_rng(3).choice(stream[warm:], 5000, replace=True)


def retune(a, p, ix):
    """Search list by the headline rule (select_backend.py, workload_recall.py): the smallest list of HEADLINE_GRID (the
    headline's 100.. plus the scaling grid's 64, 80, 96)
    whose recall@10 on 5,000 requests drawn from the stream after the warm-up (with repeats, seed 3) reaches the
    target. Answers are searched again at that list; the deep lists (complexity 500 at any list <= 500) are kept.
    The previous diskann.json/.npz are kept as diskann_pool_tuned.*"""
    out = RES / "backends" / p.name
    old_npz = out / "diskann.npz"
    if (out / "diskann_pool_tuned.json").exists():
        logger.info(f"{out}: already retuned")
        return
    q = np.load(p / "q.npy")
    xs = q.astype(np.int8)
    truth = np.load(p / "top500.npy", mmap_mode="r")
    warm, req = request_sample(p)

    def search(idx, k, L):
        ids, _ = ix.batch_search(np.ascontiguousarray(xs[idx]), k_neighbors=k, complexity=max(L, k), beam_width=a.beam,
                                 num_threads=a.threads)
        return ids.astype(np.int64)

    curve, L = {}, None
    grid = sorted(getattr(a, "grid", None) or HEADLINE_GRID)
    for L_ in grid:
        r = recall(np.asarray(truth[req, :10]), search(req, 10, L_), 10)
        curve[L_] = r
        logger.info(f"{p.name} L {L_}: recall@10 on requests {r:.4f}")
        if r >= a.target:
            L = L_
            break
    if L is None:
        raise SystemExit("target not reached")
    old = json.loads((out / "diskann.json").read_text())
    deep = np.load(old_npz)["deep_0.95"]
    if len(deep) != len(q):
        raise SystemExit(f"{old_npz}: deep lists do not cover the query pool")
    allq = np.arange(len(q))
    t0 = time.time()
    ans = np.concatenate([search(allq[c:c + 8192], 20, L) for c in range(0, len(q), 8192)])
    old_stats = old["targets"]["0.95"]
    stats = {"effort": L, "beam": a.beam, "recall_answer_at_k": recall(np.asarray(truth[:, :10]), ans, 10),
             "recall_deep_at_k": old_stats["recall_deep_at_k"], "recall_deep_at_R": old_stats["recall_deep_at_R"],
             "answer_s": time.time() - t0}
    logger.info(f"{p.name} retuned: {stats}")
    (out / "diskann.json").rename(out / "diskann_pool_tuned.json")
    old_npz.rename(out / "diskann_pool_tuned.npz")
    np.savez(out / "diskann.npz", **{"answer_0.95": ans.astype(np.int32), "deep_0.95": deep.astype(np.int32)})
    res = dict(old, curve={str(k): v for k, v in curve.items()}, targets={"0.95": stats},
               tuning={"rule": "headline", "sample": "5000 requests after warm-up, seed 3, with repeats",
                       "warmup": warm, "grid": grid, "previous_list": old_stats["effort"]})
    (out / "diskann.json").write_text(json.dumps(res, indent=1))
    logger.info(f"wrote {out}/diskann.npz, .json")


def answers(a, p, ix, nc):
    """one prep: the smallest search list with recall@10 >= target on 5,000 of its queries, then every query's answer and deep list
    -> results/backends/<prep>/{diskann.npz, diskann.json, node_cache.json}"""
    out = RES / "backends" / p.name
    out.mkdir(parents=True, exist_ok=True)
    q = np.load(p / "q.npy")
    xs = q.astype(np.int8)
    truth = np.load(p / "top500.npy", mmap_mode="r")

    def search(idx, k, L):
        ids, _ = ix.batch_search(np.ascontiguousarray(xs[idx]), k_neighbors=k, complexity=max(L, k), beam_width=a.beam,
                                 num_threads=a.threads)
        return ids.astype(np.int64)

    rng = np.random.default_rng(1)
    tune = rng.choice(len(q), 5000, replace=False)
    curve, L = {}, None
    for L_ in GRID:
        r = recall(np.asarray(truth[tune, :10]), search(tune, 10, L_), 10)
        curve[L_] = r
        logger.info(f"{p.name} L {L_}: recall@10 {r:.4f}")
        if r >= a.target:
            L = L_
            break
    if L is None:
        raise SystemExit("target not reached")
    allq = np.arange(len(q))
    t0 = time.time()
    ans = np.concatenate([search(allq[c:c + 8192], 20, L) for c in range(0, len(q), 8192)])
    deep = np.concatenate([search(allq[c:c + 8192], 500, L) for c in range(0, len(q), 8192)])
    stats = {"effort": L, "beam": a.beam, "recall_answer_at_k": recall(np.asarray(truth[:, :10]), ans, 10),
             "recall_deep_at_k": recall(np.asarray(truth[:, :10]), deep, 10),
             "recall_deep_at_R": recall(np.asarray(truth), deep, 500), "answer_s": time.time() - t0}
    logger.info(f"{p.name} answers: {stats}")
    # the key names online_sim / workloads read: answer_<target> / deep_<target>, target as written ("0.95")
    np.savez(out / "diskann.npz", **{"answer_0.95": ans.astype(np.int32), "deep_0.95": deep.astype(np.int32)})
    res = {"index": "diskann", "index_dir": str(RES / "backends" / f"spacev-n{a.n}" / "diskann"), "beam": a.beam, "n_db": a.n,
           "curve": {str(k): v for k, v in curve.items()}, "targets": {"0.95": stats}}
    (out / "diskann.json").write_text(json.dumps(res, indent=1))
    # the base node cache of every arm (workloads.py reads backends/<backend>/node_cache.json): SPACEV's 10M choice, same count
    (out / "node_cache.json").write_text(json.dumps({"chosen": {"nodes": nc}, "from": "spacev-aker-0.6 (10M)"}, indent=1))
    logger.info(f"wrote {out}/diskann.npz, .json")


if __name__ == "__main__":
    main()
