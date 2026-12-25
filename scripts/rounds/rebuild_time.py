"""Time of one sequential hnswlib build (one thread) over the first n vectors of a workload's database."""
import argparse
import json
import time
from pathlib import Path

import hnswlib
import numpy as np

from simulations.approximate_hits.prep_io import load_prep
from simulations.approximate_hits.workloads import get


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    ap.add_argument("--ef", type=int, nargs="+", default=[40])
    ap.add_argument("--m", type=int, default=32)
    a = ap.parse_args()
    db = load_prep(get(a.workload).prep_dir, native=True)[0]
    rows = []
    for n in a.sizes:
        x = np.ascontiguousarray(db[:n], dtype=np.float32)
        for ef in a.ef:
            index = hnswlib.Index(space="l2", dim=x.shape[1])
            index.init_index(max_elements=n, ef_construction=ef, M=a.m)
            index.set_num_threads(1)
            t0 = time.perf_counter()
            index.add_items(x)
            rows.append({"n": n, "ef_construction": ef, "m": a.m, "threads": 1, "seconds": time.perf_counter() - t0})
            print(rows[-1], flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"workload": a.workload, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
