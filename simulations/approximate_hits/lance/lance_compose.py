#!/usr/bin/env python3
"""LanceDB on S3 as the backend (12-02): composed single-client latency of every cache, per cell (the 20 pgvector cells).
  latency  per query = the cache path's measured time (timed run, dt_ms) + for a miss LanceDB's mean measured latency (ours: its
           miss query at its cache depth R; the others: limit 10; timing_v6/<w>-lance); speedup = LanceDB alone / that mean
  S3 GETs  full vectors read from S3 per 1,000 client queries by the backend queries (misses and audited hits): limit x refine_factor
           per query (the IVF_PQ index itself is held in memory); at $0.0004 per 1,000 GET requests (S3 Standard, us-east-1)
  recall   of hits against LanceDB's answers (what the guarantee is about)
Runs: ours results/lance_v9/<w>/<b>/timed; Aker / Proximity+ results/lance_aker/<w>/<b>/{aker,prox}_timed; QVCache
results/qvcache_det_lance/<w>/b<b>/runs/timedf_<setting>.json.
  python3 simulations/approximate_hits/lance/lance_compose.py -> results/latest/lance_compose.md
"""
import json
import glob
from pathlib import Path

import numpy as np

RES = Path("simulations/approximate_hits/results")


def done(f):
    f = Path(f)
    return f.exists() and (f.name.startswith("timedf_") or (f.parent / "DONE").exists())


def load(f):
    r = json.loads(Path(f).read_text())
    t = r["timing"]
    hit = np.asarray(t["hit"], bool)
    dt = np.asarray(t["dt_ms"], float)
    w0 = r.get("args", {}).get("warmup", 0)
    aud = np.zeros(len(hit), bool)
    if "audit_pos" in r:
        p = np.asarray(r["audit_pos"], np.int64) - w0
        aud[p[(p >= 0) & (p < len(hit))]] = True
    ret = None
    if r.get("log"):
        L = r["log"]
        s = sum(b["served"] for b in L)
        ret = sum(b["served_retention_sum"] for b in L) / max(s, 1)
    return hit, dt, aud & hit, ret


def main():
    rows = ["| cell | LanceDB ms (limit 10 / ours' miss) | system | hit % | recall of hits | mean ms | speedup | S3 GETs per 1K queries |",
            "|---|---|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(str(RES / "pg_v9" / "*" / "b*" / "timed" / "ogreedy.json"))):
        w, b = f.split("/")[-4], f.split("/")[-3]
        lt = RES / "timing_v6" / f"{w}-lance"
        lj = RES / "backends" / f"{w}-lance" / "lance.json"
        if not (lt / "backend_s50_lat.npy").exists() or not lj.exists():
            continue
        info = json.loads(lj.read_text())
        Rw, R, fd = info["deep"], info["refine_factor"], info["deep_refine_factor"]
        l10 = float(np.mean(np.load(lt / "backend_s50_lat.npy"))) * 1e3
        lR = float(np.mean(np.load(lt / f"backend_s50_lat_k{Rw}.npy"))) * 1e3
        runs = {"LanceDB alone": None, "ours": RES / "lance_v9" / w / b / "timed" / "ogreedy.json",
                "Aker": RES / "lance_aker" / w / b / "aker_timed" / "aker.json",
                "Proximity+": RES / "lance_aker" / w / b / "prox_timed" / "aker.json"}
        try:
            tag = json.loads((RES / "qvcache_det_lance" / w / b / "final.json").read_text())["setting"]
            runs["QVCache"] = RES / "qvcache_det_lance" / w / b / "runs" / f"timedf_{tag}.json"
        except OSError:
            pass
        for name, rf in runs.items():
            gets = (Rw * fd) if name == "ours" else 10 * R
            if rf is None:
                rows.append(f"| {w} {b} | {l10:.1f} / {lR:.1f} | {name} | 0.0 | - | {l10:.1f} | 1.00x | {1000 * 10 * R:.0f} |")
                continue
            if not done(rf):
                rows.append(f"| {w} {b} | {l10:.1f} / {lR:.1f} | {name} | (running) | | | | |")
                continue
            hit, dt, aud, ret = load(rf)
            lm = lR if name == "ours" else l10
            mean = float((dt + np.where(hit, 0.0, lm)).mean())
            backend_queries = (~hit).mean() + aud.mean()
            rows.append(f"| {w} {b} | {l10:.1f} / {lR:.1f} | {name} | {100 * hit.mean():.1f} | {ret if ret is None else f'{ret:.3f}'} | "
                        f"{mean:.1f} | {l10 / mean:.2f}x | {1000 * gets * backend_queries:.0f} |")
    out = RES / "latest" / "lance_compose.md"
    out.write_text("LanceDB on S3 (us-east-1, from a machine in the same region): composed single-client latency and S3 reads.\n\n" +
                   "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
