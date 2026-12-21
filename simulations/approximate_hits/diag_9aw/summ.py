"""Per-segment served %, coverage % (cache's coverage on each batch's labeled requests, weighted), servability (served /
coverage), lambda, entries, calibration fast-path weight share, for runs given as name=dir; segments of SEG requests from LO."""
import sys
import json
import numpy as np
LO, HI, SEG = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
for arg in sys.argv[4:]:
    name, d = arg.split("=")
    try:
        r = json.load(open(d + "/ogreedy.json"))
    except FileNotFoundError:
        print(f"{name:10s} running"); continue
    L = {b["t"]: b for b in r["log"]}
    C = {o["t"]: o.get("realized_prev") for o in r.get("og_log", [])}
    cells = []
    for a in range(LO, HI, SEG):
        B = [L[t] for t in sorted(L) if a < t <= a + SEG]
        if not B:
            break
        sv = 100 * sum(b["served"] for b in B) / sum(b["n"] for b in B)
        cv = [C[t] for t in sorted(L) if a < t <= a + SEG and C.get(t) is not None]
        cv = 100 * np.mean(cv) if cv else float("nan")
        lam = np.mean([b["lambda"] for b in B if b["lambda"] is not None])
        fw = [b["cal_fast_w"] / b["cal_w"] for b in B if b.get("cal_w")]
        cells.append(f"{sv:4.1f}/{cv:4.1f}/{sv / cv:.2f}/{lam:.2f}/{B[-1]['entries']}" + (f"/f{np.mean(fw):.3f}" if fw else ""))
    print(f"{name:10s} " + "  ".join(cells))
print("cells: served% / coverage% / served:coverage / mean lambda / entries at segment end [/ fast-path share of calibration weight]")
