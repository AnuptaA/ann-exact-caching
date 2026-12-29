#!/usr/bin/env python3
"""Read-only recall check of stored backend labels (fresh_backend.py labels output).

Recomputes recall@10 of the stored combined answer of every request against the exact top-10 of the database at that
request (events up to the request applied, as label_stream does with --sim-batch 1), from the union ranking in the prep.
Prints the mean over the stream, the mean and minimum per block, and the single-request points of the A6 series.

  PYTHONPATH=. .venv-ann/bin/python simulations/approximate_hits/recall_recheck.py --prep <prep> --labels <dir> \
      --schedule burst --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

from simulations.approximate_hits.fresh_backend import Events, exact_top, recall_at


def recheck(stream, rank, events, answer, k=10, block=5000, every=5000):
    present = events.initial.copy()
    rec = np.empty(len(stream))
    for i in range(len(stream)):
        ids, ins = events.upto(i)
        if len(ids):
            present[ids[ins]] = True
            present[ids[~ins]] = False
        truth = exact_top(rank[stream[i:i + 1]], present, k)
        rec[i] = recall_at(truth, answer[i:i + 1], k)
    blocks = [{"start": s, "mean": float(rec[s:s + block].mean()), "min": float(rec[s:s + block].min())}
              for s in range(0, len(rec), block)]
    return {"n": len(rec), "mean": float(rec.mean()),
            "points": {int(p): float(rec[p]) for p in range(0, len(rec), every)}, "blocks": blocks}


def load_rank(prep, kind="shell"):
    topU = np.load(Path(prep) / "topU1000.npy")
    extra = np.load(Path(prep) / f"rank_extra_{kind}.npz")
    width = extra["rows"].shape[1] if len(extra["flagged"]) else topU.shape[1]
    rank = np.full((len(topU), width), -1, dtype=np.int32)
    rank[:, :topU.shape[1]] = topU
    if len(extra["flagged"]):
        rank[extra["flagged"]] = extra["rows"]
    return rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--schedule", choices=["burst", "gradual"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=5000)
    ap.add_argument("--floor", type=float, default=0.93, help="exit 3 if a block mean is below this")
    a = ap.parse_args()
    from simulations.approximate_hits.backend_states import RequestLabels
    lab = RequestLabels(a.labels)
    res = recheck(np.asarray(lab.ids, dtype=np.int64), load_rank(a.prep), Events(a.prep, "shell", a.schedule),
                  np.asarray(lab.answer), block=a.block, every=a.block)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"recheck_{a.schedule}.json").write_text(json.dumps(res, indent=1))
    print(f"{a.schedule}: {res['n']} requests, mean recall@10 {res['mean']:.4f}")
    for b in res["blocks"]:
        print(f"  block {b['start']:>6}: mean {b['mean']:.4f} min {b['min']:.2f}")
    print("single-request points:", {k: round(v, 2) for k, v in res["points"].items()})
    low = [b["start"] for b in res["blocks"] if b["mean"] < a.floor]
    if low:
        print(f"STOP: block means below {a.floor} at {low}")
        raise SystemExit(3)


if __name__ == "__main__":
    main()
