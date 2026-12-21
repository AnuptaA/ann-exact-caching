"""Can a run's scoring set resolve each incumbent's value? For the cache before batch t: every incumbent's coverage loss if
evicted (its exclusive vectors removed), measured on the run's scoring set (dumped ids and weights, per represented request)
and on the next 10K requests (exact). usage: resol.py RUN t"""
import os
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ.get("RECAL_REPO", "/data/thesis"))
from simulations.approximate_hits.greedy_population import GreedyPopulator

PREP = Path(os.environ.get("RECAL_REPO", "/data/thesis")) / "simulations/approximate_hits/results/online/rc-diffusiondb"
top = np.load(PREP / "top128.npy", mmap_mode="r")
stream = np.load(PREP / "streams.npz")["trace"]
run, t = sys.argv[1], int(sys.argv[2])
z = np.load(f"/tmp/mx/{run}/dump/b{t}.npz")
C, K = z["ent_c"], z["ent_k"]
balls = [np.asarray(top[c][:k], np.int64) for c, k in zip(C, K)]
V = np.concatenate(balls)
own = np.repeat(np.arange(len(C)), K)
u, cnt = np.unique(V, return_counts=True)
ref = np.zeros(10_000_000, np.int32)
ref[u] = cnt
ex = ref[V] == 1
n_db = 10_000_000


def losses(req, w, n):
    pop = GreedyPopulator([np.array([0], np.int64)], np.asarray(top[req][:, :10], np.int64), n_db, 10, 0.9,
                          score_weights=np.asarray(w, np.int64))
    pop._cache_vectors(u)
    return pop.losses_if_removed(V[ex], own[ex], len(C)) / n


Lm = losses(z["sq"], z["sw"], float(z["n_s"]))
F = stream[t:t + 10000]
Lf = losses(F, np.ones(len(F)), len(F))
print(f"{run} t={t}: {len(C)} incumbents | measured loss exactly 0: {(Lm == 0).mean():.0%} | future loss 0: {(Lf == 0).mean():.0%} "
      f"| mean future loss of the measured-zero ones {1000 * Lf[Lm == 0].mean():.3f} vs the rest {1000 * Lf[Lm > 0].mean():.3f} per 1K "
      f"| correlation measured vs future {np.corrcoef(Lm, Lf)[0, 1]:.2f}")
