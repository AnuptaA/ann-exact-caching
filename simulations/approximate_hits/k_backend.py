#!/usr/bin/env python3
"""DiskANN as the backend at another k (11-30: latency and throughput for vary k at k = 100). At k = 10 every workload's DiskANN
setting was tuned to recall@10 >= 0.95; it also gives recall@1 / @5 >= 0.958, so k = 1 / 5 reuse it, but its recall@100 is below
0.95 on TriviaQA (0.915), so k = 100 gets its own search list, chosen by the same rule:

  1. the smallest search list L on a ladder whose mean recall@k (share of the exact top-k returned) over a sample of the stream's
     distinct requests (default 2,000) reaches --target;
  2. every distinct request of the stream answered at L (k results; see deep lists below);
  3. DiskANN's single-thread latency at L for k results (every 50th request after the warm-up, 10 ms gap before each search, as
     eval_timing_backend.py), the workload's base node cache.

Deep lists: when L >= R they come from the answer search (one search per request at L with R results; its first k are the
answer). When L < R they are the k = 10 file's deep lists, searched at max(L10, R) = R for every workload whose L10 <= R, which is
the search a miss with k = R would make anyway.
Writes results/backends/<w>-k<k>/{diskann.json, diskann.npz} (the same layout as the k = 10 backend: targets[<target>] effort /
beam / recall, answer_<target> [n_q, k], deep_<target> [n_q, R]; rows of requests outside the stream keep the k = 10 file's
lists) and results/timing_v6/<w>-k<k>/backend_s50_lat.npy. Needs the disk to itself (no replay running).

  PYTHONPATH=. .venv-ann/bin/python simulations/approximate_hits/k_backend.py --workload triviaqa-ip-0.6 --k 100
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
LADDER = (100, 128, 160, 200, 256, 320, 400, 500, 640, 800, 1000, 1250, 1500, 2000, 2500, 3000, 4000)


def recall(truth, ids, k):
    return float(np.mean([np.intersect1d(t[:k], a[:k]).size / k for t, a in zip(truth, ids)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--tune-n", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--sample-every", type=int, default=50)
    ap.add_argument("--gap-ms", type=float, default=10.0)
    ap.add_argument("--index-dir", default=None, help="latency phase: the index folder to open (e.g. its _tp5k folder: the node cache is "
                    "chosen from 5,000 sample searches, minutes instead of most of an hour, as in the replays)")
    ap.add_argument("--phase", choices=["all", "answers", "latency"], default="all",
                    help="answers: tune L and answer the stream (disk-heavy, not timing-sensitive: may run beside timed CPU jobs); "
                         "latency: only the single-thread latency at the L already chosen (needs a quiet disk)")
    a = ap.parse_args()
    from simulations.approximate_hits.workloads import get
    from simulations.approximate_hits.diskann_aio import open_disk_index
    from simulations.approximate_hits.eval_timing import time_backend, summary
    w = get(a.workload)
    info = w.backend_info()
    beam, L10 = info["W"], info["L"]
    z = dict(np.load(w.answers_file))
    deep10 = z[f"deep_{w.target}"]
    R = deep10.shape[1]
    q = np.load(w.prep_dir / "q.npy")
    spacev = w.name.startswith("spacev")
    xs = q.astype(np.int8) if spacev else np.ascontiguousarray(q, dtype=np.float32)
    stream = np.asarray(np.load(w.prep_dir / "streams.npz")[w.stream], dtype=np.int64)
    out = RES / "backends" / f"{w.name}-k{a.k}"
    tgt = w.target
    if a.phase in ("all", "answers"):
        answers(a, w, info, beam, L10, deep10, R, xs, stream, out, tgt, open_disk_index)
    if a.phase in ("all", "latency"):
        res = json.loads((out / "diskann.json").read_text())
        L = int(res["targets"][tgt]["effort"])
        # every --sample-every-th request after the warm-up, one at a time, the base node cache (as eval_timing_backend.py)
        nodes = w.node_cache()
        ix1 = open_disk_index(max_wait=3600, index_directory=a.index_dir or info["index_dir"], num_threads=32 if nodes else 2,
                              num_nodes_to_cache=int(nodes), cache_mechanism=1 if nodes else 0, index_prefix="ann")
        warm = min(20000, len(stream) // 5)
        req = stream[warm:]
        timed = req[np.arange(len(req)) % a.sample_every == 0]
        time_backend(ix1, np.ascontiguousarray(xs[stream[max(0, warm - 200):warm]]), a.k, L, beam, a.gap_ms)
        lat = time_backend(ix1, np.ascontiguousarray(xs[timed]), a.k, L, beam, a.gap_ms)
        lat10 = time_backend(ix1, np.ascontiguousarray(xs[timed[:200]]), 10, L10, beam, a.gap_ms)
        logger.info(f"latency at L {L}, k {a.k}: {summary(lat)}; same session, k = 10 setting on 200 requests: {summary(lat10)}")
        res["latency"] = {"node_cache": int(nodes), "k": a.k, "L": L, **summary(lat), "n": int(len(lat)), "index_dir": a.index_dir or info["index_dir"],
                          "k10_same_session": summary(lat10)}
        (out / "diskann.json").write_text(json.dumps(res, indent=1))
        lt = RES / "timing_v6" / f"{w.name}-k{a.k}"
        lt.mkdir(parents=True, exist_ok=True)
        np.save(lt / f"backend_s{a.sample_every}_lat.npy", lat)
        logger.info(f"wrote {lt}/backend_s{a.sample_every}_lat.npy")


def answers(a, w, info, beam, L10, deep10, R, xs, stream, out, tgt, open_disk_index):
    # the exact ranking eval_real_backend.py measured the k = 10 setting against (the prep's top500.npy)
    t5 = w.prep_dir / "top500.npy"
    truth = np.load(t5, mmap_mode="r") if t5.exists() else np.load(w.prep_dir / "topU1000.npy", mmap_mode="r")
    distinct = np.unique(stream)
    rng = np.random.default_rng(1)
    tune = rng.choice(distinct, min(a.tune_n, len(distinct)), replace=False)
    logger.info(f"{w.name}: k {a.k}, {len(distinct)} distinct requests, k = 10 setting L {L10} beam {beam}, deep lists R {R}")
    ix = open_disk_index(max_wait=3600, index_directory=info["index_dir"], num_threads=a.threads, num_nodes_to_cache=0,
                         index_prefix="ann")

    def search(idx, k, L):
        ids, _ = ix.batch_search(np.ascontiguousarray(xs[idx]), k_neighbors=k, complexity=max(L, k), beam_width=beam,
                                 num_threads=a.threads)
        return ids.astype(np.int64)

    curve, L = {}, None
    t_truth = np.asarray(truth[tune, :a.k])
    for L_ in LADDER:
        if L_ < a.k:
            continue
        t0 = time.time()
        r = recall(t_truth, search(tune, a.k, L_), a.k)
        curve[L_] = r
        logger.info(f"L {L_}: recall@{a.k} {r:.4f} ({time.time() - t0:.0f} s for {len(tune)} requests)")
        if r >= a.target:
            L = L_
            break
    if L is None:
        raise SystemExit(f"recall {a.target} not reached up to L {LADDER[-1]}")
    ans = np.ascontiguousarray(deep10[:, :a.k]).astype(np.int32)     # rows outside the stream: the k = 10 file's deep lists
    deep = deep10.copy()
    t0 = time.time()
    chunk = 4096
    for c0 in range(0, len(distinct), chunk):
        idx = distinct[c0:c0 + chunk]
        if L >= R:
            d_ = search(idx, R, L)
            deep[idx] = d_
            ans[idx] = d_[:, :a.k]
        else:
            ans[idx] = search(idx, a.k, L)
        logger.info(f"answers {min(c0 + chunk, len(distinct))} / {len(distinct)} ({time.time() - t0:.0f} s)")
    r_all = recall(np.asarray(truth[distinct, :a.k]), ans[distinct], a.k)
    logger.info(f"L {L}: recall@{a.k} over all {len(distinct)} distinct requests {r_all:.4f}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "diskann.npz", **{f"answer_{tgt}": ans, f"deep_{tgt}": deep.astype(np.int32)})
    res = {"index": "diskann", "index_dir": info["index_dir"], "beam": beam, "k": a.k, "from": str(w.answers_file),
           "curve": {str(k_): v for k_, v in curve.items()},
           "targets": {tgt: {"effort": L, "beam": beam, "recall_answer_at_k": r_all, "k": a.k, "deep_from": "answer search" if L >= R
                             else f"k = 10 file (searched at max({L10}, {R}))"}}}
    (out / "diskann.json").write_text(json.dumps(res, indent=1))
    logger.info(f"wrote {out}/diskann.npz, .json")


if __name__ == "__main__":
    main()
