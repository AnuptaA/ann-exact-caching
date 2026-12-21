import os
import sys
import glob
import numpy as np
sys.path.insert(0, os.environ.get("RECAL_REPO", "/data/thesis"))
from simulations.approximate_hits.greedy_population import hits_from_histograms


def oracle_served(s, y, T=0.9):
    o = np.argsort(-s, kind="stable")
    cm = np.cumsum(y[o]) / np.arange(1, len(y) + 1)
    ok = np.flatnonzero(cm >= T - 1e-12)
    return (ok[-1] + 1) / len(y) if len(ok) else 0.0


for d in sys.argv[1:]:
    print(f"== {d}")
    for f in sorted(glob.glob(f"/tmp/mx/{d}/serv_*.npz"), key=lambda x: int(x.split("_")[-1][:-4])):
        z = np.load(f, allow_pickle=True)
        s, y, cnt, bk = z["s"], z["y"], z["cnt"], z["best_k"]
        lam = float(z["lam"]) if z["lam"].shape == () and z["lam"] is not None else np.nan
        cov = hits_from_histograms(np.bincount(cnt, minlength=11), 0.9, 10)[0] / len(cnt)
        so = oracle_served(s, y)
        srv = s >= lam
        covd = cnt >= 9
        byk = " ".join(f"K{K}:{(bk[covd] == K).mean():.2f}/{srv[covd & (bk == K)].mean():.2f}" for K in (10, 20, 50, 100))
        fp = srv & (y < 0.9)
        print(f"  t={int(z['t'])}: coverage {cov:.3f} | served at the run's lambda {lam:.2f}: {srv.mean():.3f} (ret {y[srv].mean():.3f}) "
              f"| oracle-lambda served {so:.3f}, /coverage {so / cov:.2f} | covered requests by best-fit K: share/served {byk} "
              f"| served with ret<0.9: {fp.mean():.3f}")
