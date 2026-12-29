#!/usr/bin/env python3
"""Recall@10 of a disk index on the headline request sample (workload_recall.py) at the given lists and beams.

  PYTHONPATH=. .venv-ann/bin/python simulations/approximate_hits/grid_check.py --index-dir DIR \
      --preps results/online/spacev-aker-0.6 results/online/spacev-aker-0.99 --out out.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from simulations.approximate_hits.diskann_aio import open_disk_index
from simulations.approximate_hits.scale_backend import request_sample, recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--preps", nargs="+", required=True)
    ap.add_argument("--lists", type=int, nargs="+", default=[32, 64, 80, 96, 100, 128])
    ap.add_argument("--beams", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ix = open_disk_index(max_wait=3600, index_directory=a.index_dir, num_threads=a.threads, num_nodes_to_cache=0,
                         index_prefix="ann")
    res = {}
    for prep in map(Path, a.preps):
        xs = np.load(prep / "q.npy").astype(np.int8)
        truth = np.load(prep / "top500.npy", mmap_mode="r")
        _, req = request_sample(prep)
        table = {}
        for beam in a.beams:
            for L in a.lists:
                ids, _ = ix.batch_search(np.ascontiguousarray(xs[req]), k_neighbors=10, complexity=L, beam_width=beam,
                                         num_threads=a.threads)
                table[f"L{L}_W{beam}"] = recall(np.asarray(truth[req, :10]), ids.astype(np.int64), 10)
                print(prep.name, L, beam, table[f"L{L}_W{beam}"], flush=True)
        res[prep.name] = {"distinct_requests": int(len(np.unique(req))), "recall": table}
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
