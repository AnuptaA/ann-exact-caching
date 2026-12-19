#!/usr/bin/env python3
"""Memory of the official QVCache (deterministic build, in its container) after its warm-up and at the end of a stream prefix, against
the same process before the cache exists and right after it is built (round m01-memory). Two region settings: the one the tuning
starts from (16 x 8) and the largest of the grid, whose fixed state the byte model charges (32 x 16).

  QV_DIR=... QV_RES=qvcache_det_diskann python3 simulations/approximate_hits/qv_mem.py CELL:BUDGET [--max-queries N]
Needs the cell file written by baseline_settings.py qv-cell."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import qv_sweep  # noqa: E402

REGIONS = [(16, 8), (32, 16)]


def run_name(dims, buckets):
    return f"mem_r{dims}x{buckets}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cell")
    ap.add_argument("--max-queries", type=int, default=60000)
    a = ap.parse_args()
    w, b = a.cell.split(":")
    missing = []
    for dims, buckets in REGIONS:
        name = run_name(dims, buckets)
        qv_sweep._run(w, b, name, ["--det", "--D", "0.05", "--mini", "2", "--p", "0.9", "--pca-dim", str(dims), "--buckets", str(buckets),
                                   "--max-queries", str(a.max_queries), "--mem-report", f"/out/runs/{name}_mem.json"])
        if not (qv_sweep.RES / w / f"b{b}" / "runs" / f"{name}_mem.json").exists():
            missing.append(name)
    if missing:
        sys.exit(f"no memory report from {', '.join(missing)}")


if __name__ == "__main__":
    main()
