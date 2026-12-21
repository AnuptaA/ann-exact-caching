"""Structure of dumped cache states (LAION 1%): for every state at t, on the next H requests (exact top-10):
  cov     coverage hit rate (hits-only rule on the union of balls: what selection optimizes)
  single  the same rule when a request may count only the vectors of ONE ball (the best for it)
  share   among requests with >= 9 of 10 cached, the share that one ball holds >= 9 of
plus entry count, mean K, share of entries at each K, vectors per entry (union / sum of ball sizes).
usage: sb_an.py RUN_DIR PREFIX(b|s) [H] [every] -> RUN_DIR/sb_<prefix>.json"""
import os
import sys
import json
import glob
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ.get("RECAL_REPO", "/data/thesis"))
from simulations.approximate_hits.greedy_population import hits_from_histograms

PREP = Path(os.environ.get("RECAL_REPO", "/data/thesis")) / "simulations/approximate_hits/results/online/rc-diffusiondb"
run, pre = Path(sys.argv[1]), sys.argv[2]
H = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
every = int(sys.argv[4]) if len(sys.argv) > 4 else 2
top = np.load(PREP / "top128.npy", mmap_mode="r")
stream = np.load(PREP / "streams.npz")["trace"]
T, k = 0.9, 10
files = sorted(glob.glob(str(run / "dump" / f"{pre}*.npz")), key=lambda x: int(Path(x).stem[1:]))
out = []
for f in files[::every]:
    t = int(Path(f).stem[1:])
    if t + H > len(stream):
        break
    z = np.load(f)
    C, K = z["ent_c"], z["ent_k"]
    V = np.concatenate([np.asarray(top[c][:kk], np.int64) for c, kk in zip(C, K)])
    E = np.repeat(np.arange(len(C)), K)
    o = np.argsort(V, kind="stable")
    V, E = V[o], E[o]
    A = np.asarray(top[stream[t:t + H]][:, :k], np.int64)
    q = np.repeat(np.arange(len(A)), k)
    a = A.ravel()
    lo, hi = np.searchsorted(V, a, "left"), np.searchsorted(V, a, "right")
    r = np.bincount(q[hi > lo], minlength=len(A))                 # union: cached top-10 vectors
    n = hi - lo
    qq = np.repeat(q, n)
    ee = E[np.concatenate([np.arange(l, h) for l, h in zip(lo, hi)])] if n.sum() else np.empty(0, np.int64)
    key = qq * len(C) + ee
    uk, cnt = np.unique(key, return_counts=True)
    s = np.zeros(len(A), np.int64)
    np.maximum.at(s, uk // len(C), cnt)                           # best single ball
    hu = hits_from_histograms(np.bincount(r, minlength=k + 1), T, k)[0] / len(A)
    hs = hits_from_histograms(np.bincount(s, minlength=k + 1), T, k)[0] / len(A)
    full = r >= 9
    out.append(dict(t=t, entries=int(len(C)), meanK=float(K.mean()), Kshare={int(x): float((K == x).mean()) for x in (10, 20, 50, 100)},
                    union_per_ball=float(len(np.unique(V)) / len(V)), cov=float(hu), single=float(hs),
                    share=float((s[full] >= 9).mean()) if full.any() else None))
json.dump(out, open(run / f"sb_{pre}.json", "w"))
print("done", run, len(out))
