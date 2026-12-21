"""Unservable shift: after a stable start, every request is a query the cache cannot answer.

Stream = the pre-shift part of a cell's drift stream (phase 0 of `shift` or `multishift`, which holds the cold start), then a
segment of held-out queries. Held-out queries come from k-means clusters (clusters.npy) with no request in the pre-shift part.
Each query id is used once, and a query is dropped when it lies within TAU of a pre-shift query or of an earlier accepted
segment query, so the segment has no repeats and no near repeats. TAU is the median distance from a distinct pre-shift query to
its nearest other pre-shift query (the typical spacing of the queries the cache has seen). Distances are Euclidean on q.npy.

Writes `unservable` and `phase_unservable` (0 pre-shift, 1 segment) into the prep's streams.npz, and unservable.json with the
construction details. The DiskANN labels and exact top-R lists are indexed by distinct query id and cover every query of the
prep, so held-out queries need no new labels.

  python unservable_stream.py --out <prep> [--base shift|multishift] [--seed 0]
  python unservable_stream.py --out <prep> --check [--backend-file <diskann.npz>]
"""
import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

logger = logging.getLogger(__name__)

NAME = "unservable"
META = "unservable.json"
DEFAULT_SEED = 0


def base_phase(z, base: str) -> np.ndarray:
    if base == "multishift":
        return z["phase_multishift"]
    return z["phase_shift"] if "phase_shift" in z.files else z["phase"]


def spacing_threshold(vectors: np.ndarray) -> float:
    """Median distance from each vector to its nearest other vector."""
    nn = NearestNeighbors(n_neighbors=2, algorithm="brute").fit(vectors)
    dist, _ = nn.kneighbors(vectors)
    return float(np.median(dist[:, 1]))


def far_from(vectors: np.ndarray, candidates: np.ndarray, tau: float) -> np.ndarray:
    """Mask of candidates whose nearest vector is at least tau away."""
    nn = NearestNeighbors(n_neighbors=1, algorithm="brute").fit(vectors)
    dist, _ = nn.kneighbors(candidates)
    return dist[:, 0] >= tau


def greedy_separated(vectors: np.ndarray, tau: float) -> np.ndarray:
    """Mask picking vectors in order so that every picked pair is at least tau apart."""
    nn = NearestNeighbors(radius=tau, algorithm="brute").fit(vectors)
    graph = nn.radius_neighbors_graph(vectors, mode="connectivity").tolil()
    keep = np.ones(len(vectors), dtype=bool)
    for i in range(len(vectors)):
        if not keep[i]:
            continue
        for j in graph.rows[i]:
            if j > i:
                keep[j] = False
    return keep


def build(q, labels, base_stream, base_phase_ids, rng, length=None) -> dict:
    """Returns the new stream, its phase array and the construction details.

    base_phase_ids: phase of each request of base_stream; phase 0 is the pre-shift part."""
    pre = base_stream[base_phase_ids == 0]
    seen = np.unique(pre)
    seen_clusters = np.unique(labels[seen])
    held_out = np.flatnonzero(~np.isin(labels, seen_clusters))
    if not len(held_out):
        raise SystemExit("no query cluster is absent from the pre-shift part")
    tau = spacing_threshold(q[seen])
    candidates = rng.permutation(held_out)
    candidates = candidates[far_from(q[seen], q[candidates], tau)]
    candidates = candidates[greedy_separated(q[candidates], tau)]
    n_candidates = len(candidates)
    length = len(base_stream) - len(pre) if length is None else length
    segment = candidates[:length]
    stream = np.r_[pre, segment].astype(base_stream.dtype)
    phase = np.r_[np.zeros(len(pre), np.int8), np.ones(len(segment), np.int8)]
    details = {
        "tau": tau,
        "pre_requests": int(len(pre)),
        "pre_distinct": int(len(seen)),
        "pre_clusters": seen_clusters.tolist(),
        "held_out_clusters": np.setdiff1d(np.unique(labels), seen_clusters).tolist(),
        "held_out_queries": int(len(held_out)),
        "after_filters": int(n_candidates),
        "segment": int(len(segment)),
        "requested_length": int(length),
    }
    return {"stream": stream, "phase": phase, "details": details}


def add_unservable(out: Path, rng, base: str) -> dict:
    """Adds the stream to an existing prep (streams.npz written atomically)."""
    meta = json.loads((out / "meta.json").read_text())
    if meta.get("kind") != "trace":
        raise SystemExit("the unservable stream is built for trace preps (q.npy)")
    q = np.load(out / "q.npy").astype(np.float32)
    labels = np.load(out / "clusters.npy")
    z = np.load(out / "streams.npz")
    data = {k: z[k] for k in z.files}
    built = build(q, labels, data[base], base_phase(z, base), rng)
    data.update({NAME: built["stream"], f"phase_{NAME}": built["phase"]})
    tmp = out / "streams_tmp.npz"
    np.savez(tmp, **data)
    os.replace(tmp, out / "streams.npz")
    details = dict(built["details"], base=base)
    (out / META).write_text(json.dumps(details))
    logger.info(f"unservable stream: {details}")
    return details


def check(out: Path, backend_file: str = None) -> dict:
    """Verifies the stream against its specification; raises SystemExit on a violation."""
    q = np.load(out / "q.npy").astype(np.float32)
    labels = np.load(out / "clusters.npy")
    z = np.load(out / "streams.npz")
    details = json.loads((out / META).read_text())
    stream, phase = z[NAME], z[f"phase_{NAME}"]
    pre, seg = stream[phase == 0], stream[phase == 1]
    problems = []
    if len(seg) != len(np.unique(seg)):
        problems.append("segment repeats a query")
    if np.intersect1d(seg, pre).size:
        problems.append("segment repeats a pre-shift query")
    if np.intersect1d(labels[seg], labels[pre]).size:
        problems.append("segment shares a cluster with the pre-shift part")
    tau = details["tau"]
    seen = np.unique(pre)
    if not far_from(q[seen], q[seg], tau).all():
        problems.append("segment has a query within tau of a pre-shift query")
    if not greedy_separated(q[seg], tau).all():
        problems.append("segment has two queries within tau of each other")
    if backend_file is not None:
        labels_file = np.load(backend_file)
        for key in labels_file.files:
            if key.startswith(("deep_", "answer_")) and len(labels_file[key]) != len(q):
                problems.append(f"{key} does not cover every distinct query")
    if problems:
        raise SystemExit("unservable stream violates its specification: " + "; ".join(problems))
    return {"ok": True, "segment": int(len(seg)), "pre_requests": int(len(pre)), "tau": tau}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", choices=["shift", "multishift"], default="shift")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--backend-file", type=str, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.check:
        print(json.dumps(check(args.out, args.backend_file)))
    else:
        add_unservable(args.out, np.random.default_rng(args.seed), args.base)


if __name__ == "__main__":
    main()
