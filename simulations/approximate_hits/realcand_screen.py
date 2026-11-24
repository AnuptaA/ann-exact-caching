#!/usr/bin/env python3
"""Screening statistics of a candidate workload's prep (doc 9av), in its (shuffled) request order, after a 20%
warm-up. They bound what any cache can do at retention target 0.9 (k = 10) and how much of it only an
approximate cache can get:
  exact_repeat_share     requests whose query was requested before (any cache with an exact-match tier gets them)
  near9_share            requests with an earlier request whose exact top-10 shares >= 9 ids (incl. exact repeats);
                         about the requests a 0.9-retention hit can serve from one earlier answer
  near9_nonexact_share   near9 minus exact repeats: what only an approximate cache gets
  near8 / near5          the same at >= 8 / >= 5 shared ids
  d10_cv                 coefficient of variation of the 10th-neighbor distance over queries (density spread:
                         where one global distance threshold, as Aker's / QVCache's, fits poorly)
  d1_over_d10_median     median nearest / 10th-neighbor distance (neighbor separation)
  nearest_earlier_dist_over_d10_median  median, over first-time requests, of the distance to the nearest earlier
                         query relative to its own d10 (a sample of 3000)

  .venv/bin/python simulations/approximate_hits/realcand_screen.py rc-diffusiondb [rc-t2i ...]
"""
import sys
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
RES = Path("simulations/approximate_hits/results")


def screen(prep_name, warm=0.2, k=10):
    from simulations.approximate_hits.run_e2e_oracle_trace import load_base_f32
    prep = RES / "online" / prep_name
    q = np.load(prep / "q.npy")
    top = np.load(prep / "top128.npy" if (prep / "top128.npy").exists() else prep / "top500.npy", mmap_mode="r")
    top = np.asarray(top[:, :k])
    stream = np.load(prep / "streams.npz")["trace"]
    n, W = len(stream), int(warm * len(stream))
    seen = np.zeros(len(q), bool)
    rep = np.zeros(n, bool)
    best = np.zeros(n, np.int16)
    post = defaultdict(list)          # database id -> distinct queries (first requests) whose top-10 holds it
    for i, u in enumerate(stream):
        if seen[u]:
            rep[i] = True
            best[i] = k
            continue
        c = Counter()
        for v in top[u]:
            for j in post[int(v)]:
                c[j] += 1
        best[i] = max(c.values()) if c else 0
        for v in top[u]:
            post[int(v)].append(int(u))
        seen[u] = True
    m = np.arange(n) >= W
    db = load_base_f32(json.loads((prep / "meta.json").read_text())["trace"])
    uq = np.unique(stream[W:])
    rng = np.random.default_rng(0)
    smp = rng.choice(uq, size=min(20000, len(uq)), replace=False)
    d = np.stack([np.linalg.norm(np.asarray(db[top[u]], np.float32) - q[u], axis=1) for u in smp])
    d10, d1 = d[:, -1], d[:, 0]
    # nearest earlier query of first-time requests (relative to the request's d10)
    first_pos = np.flatnonzero(m & ~rep)
    sp = rng.choice(first_pos, size=min(3000, len(first_pos)), replace=False)
    rel = []
    for i in sp:
        u = stream[i]
        prev = np.unique(stream[:i])
        dist = np.sqrt(np.maximum(((q[prev] - q[u]) ** 2).sum(1), 0)).min()
        du = np.linalg.norm(np.asarray(db[top[u, -1]], np.float32) - q[u])
        rel.append(dist / max(du, 1e-12))
    out = {"workload": prep_name, "requests": int(n), "distinct": int(len(q)), "warmup": W,
           "exact_repeat_share": float(rep[m].mean()),
           "near9_share": float((best[m] >= 9).mean()),
           "near9_nonexact_share": float(((best >= 9) & ~rep)[m].mean()),
           "near8_share": float((best[m] >= 8).mean()),
           "near5_share": float((best[m] >= 5).mean()),
           "d10_cv": float(d10.std() / d10.mean()),
           "d1_over_d10_median": float(np.median(d1 / np.maximum(d10, 1e-12))),
           "nearest_earlier_dist_over_d10_median": float(np.median(rel)),
           "nearest_earlier_within_d10_share": float(np.mean(np.array(rel) <= 1.0))}
    (prep / "screen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    for w in sys.argv[1:]:
        screen(w)
