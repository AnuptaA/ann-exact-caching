#!/usr/bin/env python3
"""Full-stream PCA region count of every (dims, buckets) pair the QVCache tuning uses, per cell (region_counts.json).

One run per pair on the whole stream (D 0, 2 mini-indexes, p 0.5: the setting that inserts the most). The count depends on the
stream and the pair, not on the cache size. qv_charge.py reads the file to charge each prefix run like its full-stream run.

  QV_DIR=... QV_RES=qvcache_det QV_PCA_SAMPLE_RATE=10 python3 simulations/approximate_hits/qv_region_counts.py CELL ... [--workers 8]
"""
import sys
import json
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).parent))
from qv_sweep import RES, _run            # noqa: E402

PAIRS = [(16, 8), (32, 16), (64, 8), (16, 32), (16, 64), (24, 12), (32, 8), (64, 32)]


def run_name(dims, buckets):
    return f"regcount_r{dims}x{buckets}"


def job(w, b, dims, buckets):
    return (w, b, run_name(dims, buckets), ["--D", "0", "--mini", "2", "--p", "0.5", "--pca-dim", str(dims),
                                            "--buckets", str(buckets), "--det"])


def collect(w, b, pairs=PAIRS):
    counts = {}
    for dims, buckets in pairs:
        f = RES / w / f"b{b}" / "runs" / f"{run_name(dims, buckets)}.json"
        if f.exists():
            end = (json.loads(f.read_text()).get("pca_regions") or {}).get("end")
            if end is not None:
                counts[f"{dims}x{buckets}"] = int(end)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cells = [c.split(":") for c in a.cells]
    jobs = [job(w, b, dims, bk) for w, b in cells for dims, bk in PAIRS]
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: _run(*j), jobs))
    for w, b in cells:
        counts = collect(w, b)
        if len(counts) != len(PAIRS):
            sys.exit(f"{w}:{b}: region counts missing for {sorted(set(f'{d}x{k}' for d, k in PAIRS) - set(counts))}")
        (RES / w / f"b{b}" / "region_counts.json").write_text(json.dumps(counts, indent=1))
        print(w, b, counts, flush=True)


if __name__ == "__main__":
    main()
