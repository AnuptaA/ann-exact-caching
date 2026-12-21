"""Servability of dumped cache states under the run's own warm-up model (rebuilt by rerunning the warm-up; same seed and
code: the same model): for each state at t, on the next H requests (exact labels):
  per request: score, label (served retention of the would-be answer), cached count of its top-10, best-fit entry
  (smallest (nr + d(q, center)) / radius, the ball-fit feature) and that entry's K
usage: serv_an.py RUN_DIR PREFIX(b|s) H t1 t2 ... -> RUN_DIR/serv_<t>.npz"""
import os
os.environ["CORE_SEQ_BUILD"] = "1"
import sys
import json
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ.get("RECAL_REPO", "/data/thesis"))
from simulations.approximate_hits import online_sim as O

run, pre, H = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
ts = [int(x) for x in sys.argv[4:]]
cmd = open(run / "cmd.sh").read().split("online_sim.py", 1)[1].split()
cmd[cmd.index("--out") + 1] = "/tmp/mx/serv_tmp_out"
cmd = [c for i, c in enumerate(cmd) if not (c == "--og-dump" or (i > 0 and cmd[i - 1] == "--og-dump"))]
args = O.make_parser().parse_args(cmd)
O.K_LIMIT[0] = args.max_ball_k
D, streams = O.load(args.prep, args)
full = np.asarray(streams[args.stream])
if args.warmup is None:
    args.warmup = min(20000, len(full) // 5)
sim = O.Sim(D, full[:args.max_queries], args)
sim.warmup()
lam_by_t = {b["t"]: b["lambda"] for b in json.load(open(run / "ogreedy.json"))["log"]}
cache, Dv = sim.cache, O.db_view(D)
for t in ts:
    z = np.load(run / "dump" / f"{pre}{t}.npz")
    target = {int(c): int(K) for c, K in zip(z["ent_c"], z["ent_k"])}
    for c in [c for c in cache.entries if c not in target]:
        cache.remove(c)
    for c, K in target.items():
        if cache.entries.get(c) != K:
            cache.add(c, K)
    cache.prepare()
    F = full[t:t + H]
    s, X, near = cache.scores(F, sim.model)
    y = sim.y(F, near)
    A = O.topk_present(Dv, F, sim.k, key="answer")
    cachedmask = np.zeros(len(Dv["db"]), bool)
    cachedmask[np.asarray(cache.core.cached_ids(), np.int64)] = True
    cnt = cachedmask[A].sum(axis=1)
    cs = np.array(list(cache.entries), np.int64)
    Ks = np.array([cache.entries[c] for c in cs])
    rad = np.array([cache.geo[c][2] for c in cs])
    Cq = np.asarray(Dv["q"][cs], np.float32)
    Qf = np.asarray(Dv["q"][F], np.float32)
    db = Dv["db"]
    nr = np.sqrt(((Qf - np.asarray(db[np.asarray(near)[:, sim.k - 1]], np.float32)) ** 2).sum(axis=1))
    best = np.empty(len(F), np.int64)
    c2 = (Cq ** 2).sum(1)
    for i in range(0, len(F), 1000):
        q = Qf[i:i + 1000]
        d = np.sqrt(np.maximum((q ** 2).sum(1)[:, None] + c2[None, :] - 2 * q @ Cq.T, 0))
        best[i:i + 1000] = np.argmin((nr[i:i + 1000, None] + d) / rad[None, :], axis=1)
    np.savez(run / f"serv_{t}.npz", t=t, lam=lam_by_t.get(t), s=s, y=y, cnt=cnt, best_c=cs[best], best_k=Ks[best],
             fit=X[:, 0] + X[:, 1], ent_c=cs, ent_k=Ks)
    print("state", t, "entries", len(cs), "lam", lam_by_t.get(t), flush=True)
print("done")
