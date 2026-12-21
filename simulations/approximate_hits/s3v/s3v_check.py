#!/usr/bin/env python3
"""Checks on the S3 Vectors backend (12-01): are the stored vectors the database's, and are the recorded answers what the index
returns now (an index may keep reorganising after a bulk load)?

  load     GetVectors on --n random keys of each index: the largest difference from the database row (0 if loaded intact)
  answers  --n random distinct requests of a workload, queried again now at topK 10: recall@10 against the exact ranking of the
           fresh and of the recorded answers (s3v.npz), their overlap, and S3's distances against ours for the same results

  AWS_PROFILE=s3v .venv/bin/python simulations/approximate_hits/s3v/s3v_check.py load
  AWS_PROFILE=s3v .venv/bin/python simulations/approximate_hits/s3v/s3v_check.py answers --workload spacev-aker-0.99
"""
import sys
import json
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from s3v_load import client, BUCKET            # noqa: E402
from s3v_query import INDEX, STREAM, RES        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["load", "answers"])
    ap.add_argument("--workload")
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    c = client()
    rng = np.random.default_rng(7)
    if a.phase == "load":
        for idx in ("spacev", "triviaqa", "laion", "medrag"):
            info = json.loads((RES / "backends" / "s3v" / idx / "load.json").read_text())
            db = np.load(info["base"], mmap_mode="r")
            keys = np.sort(rng.choice(len(db), a.n, replace=False))
            worst, missing = 0.0, 0
            for lo in range(0, len(keys), 100):
                ks = keys[lo:lo + 100]
                r = c.get_vectors(vectorBucketName=BUCKET, indexName=idx, keys=[str(int(k)) for k in ks], returnData=True)
                got = {int(v["key"]): np.asarray(v["data"]["float32"], np.float32) for v in r["vectors"]}
                missing += sum(int(k) not in got for k in ks)
                for k in ks:
                    if int(k) in got:
                        worst = max(worst, float(np.abs(got[int(k)] - np.asarray(db[k], np.float32)).max()))
            print(f"{idx}: {a.n} keys, missing {missing}, largest difference {worst:g}", flush=True)
        return
    prep = RES / "online" / a.workload
    q = np.load(prep / "q.npy", mmap_mode="r")
    stream = np.asarray(np.load(prep / "streams.npz")[STREAM], dtype=np.int64)
    truth = np.load(prep / "top500.npy", mmap_mode="r")
    rec = np.load(RES / "backends" / f"{a.workload}-s3v" / "s3v.npz")["answer_s3"]
    info = json.loads((RES / "backends" / "s3v" / INDEX[a.workload] / "load.json").read_text())
    db = np.load(info["base"], mmap_mode="r")
    sample = rng.choice(np.unique(stream), a.n, replace=False)
    r_fresh, r_rec, overlap, dist_err = [], [], [], []
    for i in sample:
        x = np.asarray(q[i], np.float32)
        r = c.query_vectors(vectorBucketName=BUCKET, indexName=INDEX[a.workload], queryVector={"float32": x.tolist()}, topK=10,
                            returnDistance=True)
        ids = [int(v["key"]) for v in r["vectors"]]
        t = set(np.asarray(truth[i, :10]).tolist())
        r_fresh.append(len(t & set(ids)) / 10)
        r_rec.append(len(t & set(rec[i].tolist())) / 10)
        overlap.append(len(set(ids) & set(rec[i].tolist())) / 10)
        ours = np.linalg.norm(np.asarray(db[ids], np.float32) - x, axis=1)
        s3 = np.asarray([v["distance"] for v in r["vectors"]], np.float64)
        dist_err.append((float(np.abs(s3 - ours).max()), float(np.abs(s3 - ours ** 2).max())))
    de = np.asarray(dist_err)
    print(json.dumps({"workload": a.workload, "n": a.n, "recall10_fresh": float(np.mean(r_fresh)), "recall10_recorded": float(np.mean(r_rec)),
                      "overlap_fresh_recorded": float(np.mean(overlap)), "identical_answers": float(np.mean(np.asarray(overlap) == 1.0)),
                      "s3_distance_vs_l2_maxerr": float(de[:, 0].max()), "s3_distance_vs_l2sq_maxerr": float(de[:, 1].max())}), flush=True)


if __name__ == "__main__":
    main()
