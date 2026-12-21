"""Replay each dumped repopulation (cache before, ordered exchange events) and value every event on requests the run never
used for that decision:
  future  F = the next H requests after the batch (all requests, exact labels, weight 1)
  past    P = all requests of the last 20K (exact labels, weight 1): full information about the window
  measured  = the run's own value (hits on its scoring set) / requests the scoring set represents
Coverage hits = the hits-only mean-retention rule (T 0.9, k 10), as the selection uses.
usage: mech_an.py RUN_DIR [H] -> RUN_DIR/mech.json"""
import os
import sys
import json
import glob
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ.get("RECAL_REPO", "/data/thesis"))
from simulations.approximate_hits.greedy_population import _QueryTracker, hits_from_histograms

PREP = Path(os.environ.get("RECAL_REPO", "/data/thesis")) / "simulations/approximate_hits/results/online/rc-diffusiondb"
run = Path(sys.argv[1])
H = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
T, k = 0.9, 10
top = np.load(PREP / "top128.npy", mmap_mode="r")
stream = np.load(PREP / "streams.npz")["trace"]
n_db = int(json.loads((PREP / "meta.json").read_text()).get("n_db", 0)) or 10_000_000


def tracker(req):
    tr = _QueryTracker(np.asarray(top[np.asarray(req)][:, :k], dtype=np.int64), n_db, k)
    return tr


def hits(tr):
    return int(hits_from_histograms(tr.histogram(), T, k)[0])


rows = []
for f in sorted(glob.glob(str(run / "dump" / "b*.npz")), key=lambda x: int(Path(x).stem[1:])):
    z = np.load(f)
    t = int(z["t"])
    if t + H > len(stream):
        break
    ent = {int(c): int(K) for c, K in zip(z["ent_c"], z["ent_k"])}
    ref = np.zeros(n_db, dtype=np.int32)
    for c, K in ent.items():
        ref[np.asarray(top[c][:K], dtype=np.int64)] += 1
    cached = np.flatnonzero(ref > 0)
    F = tracker(stream[t:t + H])
    P = tracker(stream[max(0, t - 20000):t])
    F.add_vectors(cached)
    P.add_vectors(cached)
    hF0, hP0 = hits(F), hits(P)
    n_s = float(z["n_s"])
    hF, hP = hF0, hP0
    for typ, c, K, val, vec in zip(z["ev_type"], z["ev_c"], z["ev_k"], z["ev_val"], z["ev_vec"]):
        c, K = int(c), int(K)
        if typ == "e":
            ball = np.asarray(top[c][:ent[c]], dtype=np.int64)
            own = ball[ref[ball] == 1]
            ref[ball] -= 1
            del ent[c]
            F.remove_vectors(own)
            P.remove_vectors(own)
            h1, p1 = hits(F), hits(P)
            rows.append(dict(t=t, typ="e", K=ent.get(c, K), own=len(own), meas=val / n_s, fut=(hF - h1) / H,
                             past=(hP - p1) / 20000))
            hF, hP = h1, p1
        elif typ == "a":
            K0 = ent.get(c, 0)
            add = np.asarray(top[c][K0:K], dtype=np.int64)
            new = add[ref[add] == 0]
            ref[add] += 1
            ent[c] = K
            F.add_vectors(new)
            P.add_vectors(new)
            h1, p1 = hits(F), hits(P)
            rows.append(dict(t=t, typ="a", K=K, grow=int(K0 > 0), own=len(new), meas=val / n_s, fut=(h1 - hF) / H,
                             past=(p1 - hP) / 20000))
            hF, hP = h1, p1
    rows.append(dict(t=t, typ="batch", fut=(hF - hF0) / H, past=(hP - hP0) / 20000, cov_fut=hF0 / H))
json.dump(rows, open(run / "mech.json", "w"))
print("done", run, len(rows))
