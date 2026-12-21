"""Aker vs Proximity+ at their tuned settings (best hit rate with retention >= 0.89, as the headline): hit shares by kind and
retention by kind, per cell. Also the paper-default Aker (alpha_T 0.25) at each initial fraction, to see what tuning changed."""
import os
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("RECAL_REPO", "/data/thesis"))
RES = Path(os.environ.get("RECAL_REPO", "/data/thesis")) / "simulations/approximate_hits/results"
T, TOL = 0.9, 0.01


def load(d):
    out = []
    for f in sorted(d.glob("*.json")):
        m = re.match(r"(prox|init_at[0-9.]+)_([0-9.e-]+)$", f.stem)
        if not m:
            continue
        try:
            s = json.loads(f.read_text())["summary"]
        except Exception:
            continue
        out.append((m.group(1), float(m.group(2)), s))
    return out


def best(cs):
    ok = [c for c in cs if c[2]["retention_vs_backend"] >= T - TOL]
    return max(ok, key=lambda c: c[2]["hit_rate"]) if ok else None


rows = []
for wd in sorted((RES / "aker_v2").iterdir()):
    if wd.name == "medrag-ip":
        continue
    for bd in sorted(wd.iterdir()):
        cs = load(bd)
        ak = best([c for c in cs if c[0] != "prox"])
        px = best([c for c in cs if c[0] == "prox"])
        if not (ak and px):
            continue

        def desc(c):
            s = c[2]
            rk = s.get("retention_by_kind", {})
            return (f"{100 * s['hit_rate']:5.1f}% (exact {100 * s['exact_hit_share']:4.1f} / approx {100 * s['approx_hit_share']:4.1f}"
                    f" / linked {100 * s.get('linked_hit_share', 0):4.1f}; ret approx {rk.get('approx', float('nan')):.2f})")
        print(f"{wd.name:18s} {bd.name:12s} AKER {ak[0]:12s} {ak[1]:<8.4g} {desc(ak)}")
        print(f"{'':31s} PROX {'':12s} {px[1]:<8.4g} {desc(px)}")
