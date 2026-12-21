"""Who gets evicted: for each run, the evicted entries' K and the share of their ball vectors that other entries also hold
(at eviction), from consecutive cache states (s<t> dumps: legacy; b<t> dumps: Patch, state before each exchange).
usage: victims.py PREFIX RUN ..."""
import os
import sys
import glob
from pathlib import Path
import numpy as np
PREP = Path(os.environ.get("RECAL_REPO", "/data/thesis")) / "simulations/approximate_hits/results/online/rc-diffusiondb"
top = np.load(PREP / "top128.npy", mmap_mode="r")
pre = sys.argv[1]
for run in sys.argv[2:]:
    fs = sorted(glob.glob(f"/tmp/mx/{run}/dump/{pre}*.npz"), key=lambda x: int(Path(x).stem[1:]))
    prev = None
    sh, ks, kept_sh, n_states = [], [], [], 0
    for f in fs:
        z = np.load(f)
        cur = {int(c): int(K) for c, K in zip(z["ent_c"], z["ent_k"])}
        if prev is not None:
            ref = {}
            V = np.concatenate([np.asarray(top[c][:K], np.int64) for c, K in prev.items()])
            u, cnt = np.unique(V, return_counts=True)
            refc = dict(zip(u.tolist(), cnt.tolist()))
            gone = [c for c in prev if c not in cur]
            for c in gone:
                b = np.asarray(top[c][:prev[c]], np.int64)
                sh.append(np.mean([refc[v] > 1 for v in b.tolist()]))
                ks.append(prev[c])
            stay = [c for c in prev if c in cur]
            rng = np.random.default_rng(0)
            for c in rng.choice(stay, min(200, len(stay)), replace=False):
                b = np.asarray(top[c][:prev[c]], np.int64)
                kept_sh.append(np.mean([refc[v] > 1 for v in b.tolist()]))
            n_states += 1
        prev = cur
    sh, ks = np.array(sh), np.array(ks)
    print(f"{run}: {len(sh) / max(n_states, 1):.0f} evictions per batch | evicted: shared share {sh.mean():.2f} "
          f"(share of evictions with >80% of ball shared: {(sh > 0.8).mean():.2f}) | kept entries: shared share {np.mean(kept_sh):.2f} "
          f"| evicted K mix " + " ".join(f"{K}:{(ks == K).mean():.2f}" for K in (10, 20, 50, 100)))
