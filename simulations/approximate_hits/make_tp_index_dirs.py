#!/usr/bin/env python3
"""Index folders for throughput replays (11-27): every file of a DiskANN index linked, except ann_sample_data.bin, which keeps only its
first N points. DiskANN builds the node cache from searches of these sample points when an index is loaded (8 backend processes, one
after another); with the full sample (100K points) that takes about an hour per replay, with 5,000 points minutes. The cached node
count is unchanged (node_cache.json); which nodes are chosen comes from fewer sample searches. Every arm of a replay uses the same
backend, so arms stay comparable.

  python3 simulations/approximate_hits/make_tp_index_dirs.py [--n 5000] [DIR ...]  -> <index dir>_tp5k next to each index
"""
import os
import argparse
from pathlib import Path

import numpy as np

B = Path("simulations/approximate_hits/results/backends")
INDEXES = [B / "spacev10m" / "diskann", B / "index_study" / "aker_tqa" / "index", B / "medrag-ip" / "diskann",
           B / "rc-diffusiondb" / "diskann"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("dirs", nargs="*", help="11-30: these index folders only (default: the workloads' indexes)")
    a = ap.parse_args()
    for src in ([Path(x) for x in a.dirs] or INDEXES):
        dst = src.with_name(src.name + f"_tp{a.n // 1000}k")
        dst.mkdir(exist_ok=True)
        for f in src.iterdir():
            if f.name == "ann_sample_data.bin":
                continue
            link = dst / f.name
            if not link.exists():
                os.symlink(f.resolve(), link)
        s = src / "ann_sample_data.bin"
        size = s.stat().st_size
        with open(s, "rb") as fh:
            n, d = (int(x) for x in np.frombuffer(fh.read(8), dtype=np.int32))
            elem = (size - 8) // (n * d)                    # bytes per value: 1 (int8 / uint8) or 4 (float32)
            m = min(a.n, n)
            body = fh.read(m * d * elem)
        with open(dst / "ann_sample_data.bin", "wb") as fh:
            np.array([m, d], dtype=np.int32).tofile(fh)
            fh.write(body)
        print(f"{dst}: {m} of {n} sample points ({d} dims, {elem} bytes per value)")


if __name__ == "__main__":
    main()
