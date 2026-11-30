#!/usr/bin/env python3
"""11-30 automatic serving search list test (ef2auto_jobs.py; results/ef2auto_test/{default,auto}/<w>/<b>/timed, run side by side):
per cell, the v8 default (ef2 tuned offline per cell by tune_core.py) vs --core-ef2-auto 0.99 (the cache picks ef2 online): hit %,
recall of hits, decide time (stage 1: kNN + balls + shell + model, per request), serve time per hit, cache-path time per request,
mean latency with misses charged DiskANN's measured time, speedup over DiskANN alone, and the auto run's ef2 (warm-up choice, the
values it served with and how often it changed, tuning time).

  python3 simulations/approximate_hits/analyze_ef2auto.py [--md results/latest/ef2auto_table.md]
"""
import sys

import glob
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_debt as A          # noqa: E402

RES = Path("simulations/approximate_hits/results")
ROOT = RES / "ef2auto_test"


def one(d):
    r = A.load(d)
    if r is None:
        return None
    t = r["timing"]
    hit = np.asarray(t["hit"], bool)
    dt = np.asarray(t["dt_ms"], float)
    back = float(np.mean(np.load(r["args"]["timing_compose"]))) * 1e3
    lat = dt + np.where(hit, 0.0, back)
    s = A.stats(*A.batches(r))
    st = t.get("stage_ms") or {}
    decide = sum(st.get(x, 0.0) for x in ("knn", "balls", "shell", "model"))
    out = {"hit": 100 * s["hit"], "ret": s["ret"], "decide": decide, "serve": (t.get("stage_ms_hit") or {}).get("serve", float("nan")),
           "cache": float(dt.mean()), "lat": float(lat.mean()), "speedup": back / float(lat.mean()), "ef2": int(r["args"]["core_ef2"]),
           "back": back}
    ev = r.get("events", [])
    au = [e for e in ev if e.get("event") == "ef2_auto"]
    if au:
        applied = [au[0]["ef2"]] + [e["ef2"] for e in ev if e.get("event") == "ef2_set"]
        out.update(ef2_warm=au[0]["ef2"], ef2_vals=sorted(set(applied)), ef2_changes=len(applied) - 1, ef2_final=applied[-1],
                   tune_s=float(sum(e.get("s", 0.0) for e in au)), overlap_cap=min(e["overlap"] for e in au if e["ef2"] == 2048)
                   if any(e["ef2"] == 2048 for e in au) else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    cells = sorted({tuple(Path(f).parts[-3:-1]) for f in glob.glob(str(ROOT / "*" / "*" / "b*" / "timed"))})
    rows = []
    hdr = ("| cell | DiskANN ms | ef2 (default) | ef2 (auto: warm-up / served) | hit % | recall | decide ms | serve ms/hit | "
           "cache ms | mean ms | speedup |")
    rows.append(hdr)
    rows.append("|" + "---|" * 11)
    for w, b in cells:
        d0, d1 = one(ROOT / "default" / w / b / "timed"), one(ROOT / "auto" / w / b / "timed")
        if d0 is None or d1 is None:
            rows.append(f"| {w} {b} | (running) |" + " |" * 9)
            continue
        vals = "/".join(map(str, d1.get("ef2_vals", [])))
        rows.append(f"| {w} {b} | {d0['back']:.1f} | {d0['ef2']} | {d1.get('ef2_warm')} / {vals} ({d1.get('ef2_changes')} changes) | "
                    f"{d0['hit']:.1f} -> {d1['hit']:.1f} | {d0['ret']:.3f} -> {d1['ret']:.3f} | {d0['decide']:.2f} -> {d1['decide']:.2f} | "
                    f"{d0['serve']:.2f} -> {d1['serve']:.2f} | {d0['cache']:.2f} -> {d1['cache']:.2f} | {d0['lat']:.2f} -> {d1['lat']:.2f} | "
                    f"{d0['speedup']:.2f}x -> {d1['speedup']:.2f}x |")
    txt = "\n".join(rows)
    print(txt)
    if a.md:
        Path(a.md).write_text("Automatic serving search list (11-30): v8 default (ef2 tuned offline per cell) -> --core-ef2-auto 0.99, "
                              "side by side.\n\n" + txt + "\n")


if __name__ == "__main__":
    main()
