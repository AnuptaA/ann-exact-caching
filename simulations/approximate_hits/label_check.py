#!/usr/bin/env python3
"""Label check of the scaling preps: the exact top-10 of 100 random queries by brute force over the first N base vectors
(float64 distances, ties by id), against the top-500 label file of the prep (results/online/<cell>/top500.npy) that every
system reads at that size. Also compares random base rows with the raw SPACEV1B pieces.

  python simulations/approximate_hits/label_check.py spacev-aker-0.6-n100000000 out.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
RES = REPO / "simulations/approximate_hits/results/online"
BASE = REPO / "datasets/aker/spacev1b/spacev-100m-f32.npy"
PIECES = REPO / "datasets/aker/spacev1b/base"
K, N_QUERIES, SEED, BLOCK = 10, 100, 20261225, 250_000


def brute_force(q, db, n):
    """exact top-K ids and distances of every query row over db[:n]"""
    qq = (q * q).sum(1)[:, None]
    best_d = np.full((len(q), K), np.inf)
    best_i = np.full((len(q), K), -1, np.int64)
    for lo in range(0, n, BLOCK):
        x = np.asarray(db[lo:min(n, lo + BLOCK)], dtype=np.float64)
        d = qq + (x * x).sum(1)[None, :] - 2.0 * (q @ x.T)
        part = np.argpartition(d, K + 5, axis=1)[:, :K + 6]
        dk = np.take_along_axis(d, part, 1)
        cd, ci = np.concatenate([best_d, dk], 1), np.concatenate([best_i, part + lo], 1)
        order = np.lexsort((ci, cd), axis=1)[:, :K]
        best_d, best_i = np.take_along_axis(cd, order, 1), np.take_along_axis(ci, order, 1)
    return best_i, best_d


def exact_dist(q, db, ids):
    """squared distances from each query to the given ids (rows of ids)"""
    out = np.empty(ids.shape)
    for r in range(len(q)):
        x = np.asarray(db[np.sort(ids[r])], dtype=np.float64)
        order = np.argsort(np.argsort(ids[r], kind="stable"), kind="stable")
        out[r] = ((x - q[r]) ** 2).sum(1)[order]
    return out


def base_vs_raw(db, n, count=2000):
    """random base rows against the raw int8 pieces of SPACEV1B (header: 8 bytes, then 100 bytes per vector)"""
    from scale_big_prep import read_bytes
    rng = np.random.default_rng(SEED)
    rows = np.sort(rng.choice(n, count, replace=False))
    bad = 0
    try:
        for r in rows:
            raw = np.frombuffer(read_bytes(8 + int(r) * 100, 100), np.int8).astype(np.float32)
            bad += int(not np.array_equal(raw, np.asarray(db[r])))
    except OSError as e:
        return {"skipped": str(e)}
    return {"checked": int(count), "mismatched": bad}


def main():
    cell, out = sys.argv[1], Path(sys.argv[2])
    t0 = time.time()
    meta = json.loads((RES / cell / "meta.json").read_text())
    n = int(meta["n_db_prefix"])
    q_all = np.load(RES / cell / "q.npy")
    top = np.load(RES / cell / "top500.npy", mmap_mode="r")
    idx = np.sort(np.random.default_rng(SEED).choice(len(q_all), N_QUERIES, replace=False))
    q = np.asarray(q_all[idx], dtype=np.float64)
    db = np.load(BASE, mmap_mode="r")
    bf_i, bf_d = brute_force(q, db, n)
    label = np.asarray(top[idx, :K], dtype=np.int64)
    label_d = exact_dist(q, db, label)
    same_set = [set(a) == set(b) for a, b in zip(bf_i, label)]
    same_order = [bool(np.array_equal(a, b)) for a, b in zip(bf_i, label)]
    same_dist = [bool(np.array_equal(np.sort(a), np.sort(b))) for a, b in zip(bf_d, label_d)]
    bad = [i for i, ok in enumerate(same_dist) if not ok]
    res = {
        "cell": cell, "n_db_prefix": n, "n_queries_in_file": int(len(q_all)), "n_checked": N_QUERIES, "seed": SEED,
        "labels_file": str((RES / cell / "top500.npy").relative_to(REPO)), "labels_shape": list(top.shape),
        "q_file": str((RES / cell / "q.npy").relative_to(REPO)), "base_file": str(BASE.relative_to(REPO)),
        "same_id_set": int(sum(same_set)), "same_order": int(sum(same_order)), "same_distances": int(sum(same_dist)),
        "label_ids_out_of_prefix": int((label >= n).sum()),
        "mismatches": [{"query": int(idx[i]), "label_ids": label[i].tolist(), "brute_ids": bf_i[i].tolist(),
                        "label_dist": label_d[i].tolist(), "brute_dist": bf_d[i].tolist()} for i in bad[:10]],
        "base_vs_raw": base_vs_raw(db, n), "seconds": round(time.time() - t0, 1),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "mismatches"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
