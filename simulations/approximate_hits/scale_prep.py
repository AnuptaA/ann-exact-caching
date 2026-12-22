#!/usr/bin/env python3
"""Dataset scaling (11-28, eval plan item 9: SPACEV 1M / 3M / 10M first): a prep whose database is the first N vectors of the SPACEV
10M base, with the same queries and request streams as the 10M prep and the exact top-500 recomputed over the subset.
-> results/online/<prep>-n<N>/ (meta.json: kind trace, the same trace, n_db_prefix N; q.npy / streams.npz / clusters.npy hard-linked)
Every loader (online_sim.load, prep_io.load_prep) cuts the base to its first N vectors when n_db_prefix is set.

  OMP_NUM_THREADS=48 python3 simulations/approximate_hits/scale_prep.py spacev-aker-0.99 1000000
"""
import os
import sys
import json
import time
import logging
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)
RES = Path("simulations/approximate_hits/results/online")


def main():
    src_name, n = sys.argv[1], int(sys.argv[2])
    from simulations.approximate_hits.run_e2e_oracle_trace import load_base_f32
    from simulations.approximate_hits.run_e2e_oracle_sift import exact_topk, exact_topk_blocked
    src, dst = RES / src_name, RES / f"{src_name}-n{n}"
    if (dst / "PREP_DONE").exists():
        logger.info(f"{dst} done")
        return
    meta = json.loads((src / "meta.json").read_text())
    assert meta["kind"] == "trace", meta
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("q.npy", "streams.npz", "clusters.npy"):
        if (src / f).exists() and not (dst / f).exists():
            os.link(src / f, dst / f)
    base = load_base_f32(meta["trace"])
    db = base[:n]
    if n == len(base) and (src / "top500.npy").exists():     # the whole base: its own exact top-500
        if not (dst / "top500.npy").exists():
            os.link(src / "top500.npy", dst / "top500.npy")
        (dst / "meta.json").write_text(json.dumps({"kind": "trace", "trace": meta["trace"], "n_db_prefix": n, "source": src_name}))
        (dst / "PREP_DONE").touch()
        return
    q = np.ascontiguousarray(np.load(src / "q.npy"), dtype=np.float32)
    logger.info(f"{src_name}: exact top-500 of {len(q)} queries over the first {n} of {len(base)} vectors")
    t0 = time.time()
    db_ = np.ascontiguousarray(db)
    top = exact_topk(q, db_, 500, chunk=256) if n <= 2_000_000 else exact_topk_blocked(q, db_, 500)
    np.save(dst / "top500.npy", np.asarray(top, dtype=np.int32))
    (dst / "meta.json").write_text(json.dumps({"kind": "trace", "trace": meta["trace"], "n_db_prefix": n, "source": src_name}))
    (dst / "PREP_DONE").touch()
    logger.info(f"wrote {dst} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
