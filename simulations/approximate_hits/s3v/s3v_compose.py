#!/usr/bin/env python3
"""S3 Vectors as the backend (12-01): composed single-client latency and query cost of every cache, per cell (the 20 pgvector cells).
  latency  per query = the cache path's measured time (timed run, dt_ms) + for a miss S3 Vectors' mean measured latency (ours: its
           deep-list query, topK 100; the others: topK 10; timing_v6/<w>-s3v); speedup = S3 Vectors alone / that mean
  cost     S3 Vectors query charges per 1,000 client queries: (misses + audited hits) x the per-query price of the index (request fee +
           data processed, us-east-1 list prices 12-01; results returned stay in the free 512 KB); the no-cache arm pays for every query
  recall   of hits against S3 Vectors' answers (what the guarantee is about) and against the exact top-10
Runs: ours results/s3v_v9/<w>/<b>/timed; Aker / Proximity+ results/s3v_aker/<w>/<b>/{aker,prox}_timed; QVCache
results/qvcache_det_s3/<w>/b<b>/runs/timedf_<setting>.json.
  python3 simulations/approximate_hits/s3v/s3v_compose.py -> results/latest/s3v_compose.md
"""
import json
import glob
from pathlib import Path

import numpy as np

RES = Path("simulations/approximate_hits/results")
INDEX = {"spacev-aker-0.6": ("spacev", 10_000_000, 100), "spacev-aker-0.99": ("spacev", 10_000_000, 100),
         "triviaqa-ip-0.6": ("triviaqa", 10_000_000, 769), "triviaqa-ip-0.99": ("triviaqa", 10_000_000, 769),
         "rc-diffusiondb": ("laion", 9_646_707, 512), "medrag-ip-100k": ("medrag", 23_888_832, 769)}


def price_per_query(n, dim, key_bytes=8):
    """us-east-1 (12-01): $2.50 per million requests + data processed = index size x $0.004/TB (first 100K vectors), $0.002/TB (to
    10M), $0.0004/TB (beyond)"""
    v = dim * 4 + key_bytes
    tb = lambda m: m * v / 1e12
    dp = tb(min(n, 100_000)) * 0.004 + tb(max(0, min(n, 10_000_000) - 100_000)) * 0.002 + tb(max(0, n - 10_000_000)) * 0.0004
    return 2.5e-6 + dp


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
    rows = ["| cell | S3 Vectors ms (topK 10 / 100) | system | hit % | recall of hits vs S3 | mean ms | speedup | $ per 1K queries |",
            "|---|---|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(str(RES / "pg_v8" / "*" / "b*" / "timed" / "ogreedy.json"))):
        w, b = f.split("/")[-4], f.split("/")[-3]
        lt = RES / "timing_v6" / f"{w}-s3v"
        if not (lt / "backend_s50_lat.npy").exists():
            continue
        l10 = float(np.mean(np.load(lt / "backend_s50_lat.npy"))) * 1e3
        l100 = float(np.mean(np.load(lt / "backend_s50_lat_k100.npy"))) * 1e3
        idx, n, dim = INDEX[w]
        pq = price_per_query(n, dim)
        runs = {"S3 Vectors alone": None, "ours": RES / "s3v_v9" / w / b / "timed" / "ogreedy.json",
                "Aker": RES / "s3v_aker" / w / b / "aker_timed" / "aker.json", "Proximity+": RES / "s3v_aker" / w / b / "prox_timed" / "aker.json"}
        try:
            tag = json.loads((RES / "qvcache_det_s3" / w / b / "final.json").read_text())["setting"]
            runs["QVCache"] = RES / "qvcache_det_s3" / w / b / "runs" / f"timedf_{tag}.json"
        except OSError:
            pass
        for name, rf in runs.items():
            if rf is None:
                rows.append(f"| {w} {b} | {l10:.1f} / {l100:.1f} | {name} | 0.0 | - | {l10:.1f} | 1.00x | {1000 * pq:.4f} |")
                continue
            if not done(rf):
                rows.append(f"| {w} {b} | {l10:.1f} / {l100:.1f} | {name} | (running) | | | | |")
                continue
            hit, dt, aud, ret = load(rf)
            lm = l100 if name == "ours" else l10
            mean = float((dt + np.where(hit, 0.0, lm)).mean())
            backend_queries = (~hit).mean() + aud.mean()
            rows.append(f"| {w} {b} | {l10:.1f} / {l100:.1f} | {name} | {100 * hit.mean():.1f} | {ret if ret is None else f'{ret:.3f}'} | "
                        f"{mean:.1f} | {l10 / mean:.2f}x | {1000 * pq * backend_queries:.4f} |")
    out = RES / "latest" / "s3v_compose.md"
    out.write_text("S3 Vectors (us-east-1, from a machine in the same region): composed single-client latency and query charges.\n\n" +
                   "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
