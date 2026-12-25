#!/usr/bin/env python3
"""Deep-list labels at another depth R for a DiskANN backend (same index, search list L and beam W as the k = 10 setting).

Every distinct request of the stream is searched at max(L, R) with R results. The answer rows and the rows outside the stream are
the k = 10 file's; deep rows outside the stream keep its lists, padded with -1. Writes <out>/diskann.npz and diskann.json.
Needs the disk to itself (no replay running).

  PYTHONPATH=. .venv-ann/bin/python simulations/approximate_hits/deep_labels.py --workload rc-diffusiondb --R 250
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)
RES = Path("simulations/approximate_hits/results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--R", type=int, required=True)
    ap.add_argument("--out", default=None, help="default results/backends/<workload>-r<R>")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--extend", default=None, help="labels dir to extend: its searched rows are kept and only new requests are searched")
    ap.add_argument("--narrower", action="store_true", help="allow R below the stored depth; other rows keep the first R ids")
    ap.add_argument("--limit", type=int, default=None, help="search only the distinct requests among the first n of the stream (dry run)")
    a = ap.parse_args()
    from simulations.approximate_hits.workloads import get
    from simulations.approximate_hits.diskann_aio import open_disk_index
    w = get(a.workload)
    info = w.backend_info()
    z = dict(np.load(w.answers_file))
    tgt = w.target
    deep_old = z[f"deep_{tgt}"]
    if a.R <= deep_old.shape[1] and not a.narrower:
        raise SystemExit(f"labels already hold {deep_old.shape[1]} results per request")
    q = np.load(w.prep_dir / "q.npy")
    xs = q.astype(np.int8) if w.name.startswith("spacev") else np.ascontiguousarray(q, dtype=np.float32)
    stream = np.asarray(np.load(w.prep_dir / "streams.npz")[w.stream], dtype=np.int64)
    distinct = np.unique(stream[:a.limit] if a.limit else stream)
    if a.extend:
        done = np.load(Path(a.extend) / "diskann.npz")[f"deep_{tgt}"]
        if done.shape[1] != a.R:
            raise SystemExit(f"{a.extend} holds {done.shape[1]} results per request, not {a.R}")
        distinct = distinct[done[distinct, a.R - 1] < 0]
    out = Path(a.out) if a.out else RES / "backends" / f"{w.name}-r{a.R}"
    logger.info(f"{w.name}: {len(distinct)} requests, R {a.R}, L {info['L']}, beam {info['W']}")
    ix = open_disk_index(max_wait=3600, index_directory=info["index_dir"], num_threads=a.threads, num_nodes_to_cache=0,
                         index_prefix="ann")
    deep = np.full((deep_old.shape[0], a.R), -1, dtype=np.int32)
    width = min(a.R, deep_old.shape[1])
    deep[:, :width] = deep_old[:, :width]
    if a.extend:
        deep = done.copy()
    t0 = time.time()
    chunk = 4096
    agree = []
    for c0 in range(0, len(distinct), chunk):
        idx = distinct[c0:c0 + chunk]
        ids, _ = ix.batch_search(np.ascontiguousarray(xs[idx]), k_neighbors=a.R, complexity=max(info["L"], a.R),
                                 beam_width=info["W"], num_threads=a.threads)
        deep[idx] = ids.astype(np.int32)
        k_old = min(10, deep_old.shape[1])
        agree.append(np.mean([len(np.intersect1d(o[:k_old], n[:k_old])) / k_old for o, n in zip(deep_old[idx], ids)]))
        logger.info(f"{min(c0 + chunk, len(distinct))} / {len(distinct)} ({time.time() - t0:.0f} s)")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "diskann.npz", **{f"answer_{tgt}": z[f"answer_{tgt}"], f"deep_{tgt}": deep})
    res = {"index": "diskann", "index_dir": info["index_dir"], "beam": info["W"], "L": info["L"], "R": a.R, "from": str(w.answers_file),
           "requests_searched": int(len(distinct)), "top10_overlap_with_old_deep": float(np.mean(agree)),
           "targets": {tgt: {"effort": info["L"], "beam": info["W"], "recall_answer_at_k": info["recall"]}}}
    (out / "diskann.json").write_text(json.dumps(res, indent=1))
    logger.info(f"wrote {out}/diskann.npz, .json; top-10 overlap with the old deep lists {res['top10_overlap_with_old_deep']:.4f}")


if __name__ == "__main__":
    main()
