import sys
import json
import numpy as np
for d in sys.argv[1:]:
    R = json.load(open(f"/tmp/mx/{d}/mech.json"))
    B = [r for r in R if r["typ"] == "batch"]
    E = [r for r in R if r["typ"] == "e"]
    A = [r for r in R if r["typ"] == "a"]
    f = lambda L, k: 1000 * np.sum([r[k] for r in L]) / max(len(B), 1)     # per batch, hits per 1K requests
    print(f"== {d}: {len(B)} batches, {len(A) / max(len(B), 1):.0f} adds and {len(E) / max(len(B), 1):.0f} evictions per batch")
    print(f"   per batch, coverage hits per 1K requests:   measured  past(all 20K, exact)  future(next 10K)")
    print(f"     additions (gain)                          {f(A, 'meas'):8.2f}  {f(A, 'past'):8.2f}  {f(A, 'fut'):8.2f}")
    print(f"     evictions (loss)                          {f(E, 'meas'):8.2f}  {f(E, 'past'):8.2f}  {f(E, 'fut'):8.2f}")
    print(f"     net change                                {f(A, 'meas') - f(E, 'meas'):8.2f}  {np.mean([b['past'] for b in B]) * 1000:8.2f}  {np.mean([b['fut'] for b in B]) * 1000:8.2f}")
    for K in (10, 20, 50, 100):
        a = [r for r in A if r["K"] == K and not r.get("grow")]
        g = [r for r in A if r["K"] == K and r.get("grow")]
        e = [r for r in E if r["K"] == K]
        print(f"     K={K:3d}: new {len(a) / len(B):5.1f}/batch meas {f(a, 'meas'):6.2f} fut {f(a, 'fut'):6.2f} | grown {len(g) / len(B):4.1f} meas {f(g, 'meas'):5.2f} fut {f(g, 'fut'):5.2f} | evicted {len(e) / len(B):5.1f} meas {f(e, 'meas'):6.2f} fut {f(e, 'fut'):6.2f}")
    z = [r for r in E if r["meas"] == 0]
    print(f"   evictions with measured loss 0: {len(z) / max(len(E), 1):.0%}; their future loss {f(z, 'fut'):.2f} per batch")
