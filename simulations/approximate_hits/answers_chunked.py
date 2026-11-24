#!/usr/bin/env python3
"""Stored DiskANN answers for a prep in two phases, so the first experiments can start on a prefix of the stream (doc 9av).

eval_real_backend.py --fixed --share-deep searches every distinct query in ONE batch (hours on this disk, ~60 MB/s, no
partial result). Here the queries are searched in chunks, in order of first appearance in the stream:

  --phase A   the distinct queries of the first --prefix requests of the stream -> results/backends/<name>/diskann.npz
              (rows of the other queries: -1) and diskann.json ("partial": the prefix); runs on the prefix use
              online_sim.py --max-queries <prefix>
  --phase B   every remaining query; rewrites diskann.npz / diskann.json as the complete files (same format as
              eval_real_backend.py: answer_<t> [n, answer_depth], deep_<t> [n, R], targets.<t> stats)

One search per query at search list L >= R (the top-R list's first answer_depth ids are the answer; checked on 200 queries).

  .venv-ann/bin/python simulations/approximate_hits/answers_chunked.py --prep .../online/rc-nq --out-name rc-nq \
      --index-dir .../index --beam 32 --fixed 0.95:800 --phase A --prefix 50000
"""
import sys
import json
import time
import argparse
import logging
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
import numpy as np

from simulations.approximate_hits.eval_real_backend import load, Index, recall, RES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--out-name", required=True)
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--fixed", required=True, help="target:search_list")
    ap.add_argument("--phase", choices=["A", "B"], required=True)
    ap.add_argument("--prefix", type=int, default=50000, help="requests of the stream phase A covers")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--R", type=int, default=500)
    ap.add_argument("--answer-depth", type=int, default=20)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--diskann-pq-bytes", type=int, default=256)
    ap.add_argument("--build-gb", type=float, default=96.0)
    args = ap.parse_args()
    prep = Path(args.prep)
    out = RES / "backends" / args.out_name
    out.mkdir(parents=True, exist_ok=True)
    tgt, e = args.fixed.split(":")
    e = int(e)
    assert e >= args.R, "needs search list >= R"
    db, q, truth = load(prep)
    ix = Index("diskann", db, args, out)
    stream = np.load(prep / "streams.npz")["trace"]
    _, first = np.unique(stream, return_index=True)
    order = stream[np.sort(first)]                      # distinct queries by first appearance
    n_a = len(np.unique(stream[:args.prefix]))
    assert np.array_equal(np.sort(order[:n_a]), np.unique(stream[:args.prefix]))
    npz = out / "diskann.npz"
    n = len(q)
    if args.phase == "A":
        ans = np.full((n, args.answer_depth), -1, np.int32)
        deep = np.full((n, args.R), -1, np.int32)
        todo = order[:n_a]
        rng = np.random.default_rng(1)
        chk = rng.choice(todo, 200, replace=False)
        same = np.mean([np.array_equal(a, b) for a, b in
                        zip(ix.search(q[chk], args.answer_depth, e), ix.search(q[chk], args.R, e)[:, :args.answer_depth])])
        logger.info(f"share-deep check: {same:.3f} of 200 queries identical")
        if same < 0.99:
            raise SystemExit("share-deep: answers differ")
    else:
        z = np.load(npz)
        ans, deep = z[f"answer_{tgt}"].copy(), z[f"deep_{tgt}"].copy()
        todo = np.array([x for x in order if deep[x, 0] < 0], dtype=np.int64)
    logger.info(f"phase {args.phase}: {len(todo)} queries of {n} distinct, search list {e}, beam {args.beam}")
    t0 = time.time()
    for s in range(0, len(todo), args.chunk):
        ids = todo[s:s + args.chunk]
        d = ix.search(q[ids], args.R, e).astype(np.int32)
        deep[ids] = d
        ans[ids] = d[:, :args.answer_depth]
        if (s // args.chunk) % 5 == 0:
            el = time.time() - t0
            logger.info(f"  {s + len(ids)} / {len(todo)} queries, {el / 60:.1f} min, eta {el / (s + len(ids)) * (len(todo) - s - len(ids)) / 60:.1f} min")
    done = deep[:, 0] >= 0
    stats = {"effort": e, "beam": args.beam,
             "recall_answer_at_k": recall(truth[done], ans[done], args.k),
             "recall_deep_at_k": recall(truth[done], deep[done], args.k),
             "recall_deep_at_R": recall(truth[done], deep[done], args.R)}
    res = {"index": "diskann", "index_dir": args.index_dir, "beam": args.beam, "build_s": ix.build_s, "curve": {},
           "targets": {tgt: stats}}
    if not done.all():
        res["partial"] = {"queries_done": int(done.sum()), "of": int(n), "prefix_requests": args.prefix}
    np.savez(out / "diskann.tmp.npz", **{f"answer_{tgt}": ans, f"deep_{tgt}": deep})
    (out / "diskann.tmp.npz").replace(npz)
    (out / "diskann.json").write_text(json.dumps(res, indent=1))
    logger.info(f"wrote {npz} ({int(done.sum())} / {n} queries) target {tgt}: {stats}")


if __name__ == "__main__":
    main()
