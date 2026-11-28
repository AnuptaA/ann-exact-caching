#!/usr/bin/env python3
"""Dataset scaling past 10M (11-28, eval plan item 9: the 30M and 100M points). Our SPACEV 10M base is the first 10M vectors of SPACEV1B
(checked on the first 1,000 rows), so the larger points take longer prefixes of SPACEV1B (datasets/aker/spacev1b/base/vectors_*.bin,
the SPTAG repository's 4 GB pieces of one int8 file: int32 count, int32 dimension, then 100 bytes per vector across the pieces).

  base   datasets/aker/spacev1b/spacev-100m-f32.npy: the first 100M vectors as float32 (40 GB, memory-mapped by the simulators)
  prep   results/online/<w>-n<N>/: like scale_prep.py (same queries and streams; meta n_db_prefix N, plus base_file = the 100M file),
         exact top-500 over the first N vectors by FAISS brute force (faiss.knn per 10M block, all threads), merged by (distance, id)

  .venv-core/bin/python simulations/approximate_hits/scale_big_prep.py base
  .venv-core/bin/python simulations/approximate_hits/scale_big_prep.py prep spacev-aker-0.99 30000000
"""
import os
import sys
import json
import time
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parent.parent.parent
SRC = REPO / "datasets/aker/spacev1b/base"
BASE = REPO / "datasets/aker/spacev1b/spacev-100m-f32.npy"
RES = REPO / "simulations/approximate_hits/results/online"
N_BASE, D = 100_000_000, 100
BLOCK = 10_000_000


def read_bytes(off, n):
    """n bytes at offset off of the concatenated pieces"""
    size = os.path.getsize(SRC / "vectors_1.bin")
    out, i = bytearray(), off // size + 1
    off -= (i - 1) * size
    while len(out) < n:
        with open(SRC / f"vectors_{i}.bin", "rb") as f:
            f.seek(off)
            out += f.read(n - len(out))
        i, off = i + 1, 0
    return bytes(out)


def base():
    n, d = np.frombuffer(read_bytes(0, 8), np.int32)
    assert d == D, d
    logger.info(f"SPACEV1B header: {n} vectors, {d} dimensions; writing the first {N_BASE:,} as float32 to {BASE}")
    tmp = BASE.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(N_BASE, D))
    step = 1_000_000
    for lo in range(0, N_BASE, step):
        out[lo:lo + step] = np.frombuffer(read_bytes(8 + lo * D, step * D), np.int8).reshape(step, D)
    out.flush()
    ten = np.load(REPO / "datasets/aker/spacev-10m-f32.npy", mmap_mode="r")
    for s in (0, 5_000_000, 9_999_000):
        assert np.array_equal(np.asarray(out[s:s + 1000]), np.asarray(ten[s:s + 1000])), s
    del out
    os.replace(tmp, BASE)
    logger.info("done; rows 0-1k, 5M-5M+1k, 9.999M-10M equal the 10M base")


def prep(src_name, n):
    import faiss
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
    db = np.load(BASE, mmap_mode="r")
    q = np.ascontiguousarray(np.load(src / "q.npy"), dtype=np.float32)
    logger.info(f"{src_name}: exact top-500 of {len(q)} queries over the first {n:,} vectors ({faiss.omp_get_max_threads()} threads)")
    t0 = time.time()
    bestD = np.full((len(q), 500), np.inf, np.float32)
    bestI = np.full((len(q), 500), -1, np.int64)
    for lo in range(0, n, BLOCK):
        X = np.ascontiguousarray(db[lo:min(n, lo + BLOCK)])
        Dk, Ik = faiss.knn(q, X, 500)
        Ik = Ik + lo
        Dc, Ic = np.concatenate([bestD, Dk], 1), np.concatenate([bestI, Ik], 1)
        o = np.lexsort((Ic, Dc), axis=1)[:, :500]          # by distance, then by id (the stable order of a full sort)
        bestD, bestI = np.take_along_axis(Dc, o, 1), np.take_along_axis(Ic, o, 1)
        logger.info(f"  {min(n, lo + BLOCK):,} vectors done, {time.time() - t0:.0f} s")
    np.save(dst / "top500.npy", bestI.astype(np.int32))
    (dst / "meta.json").write_text(json.dumps({"kind": "trace", "trace": meta["trace"], "n_db_prefix": n, "source": src_name,
                                               "base_file": str(BASE.relative_to(REPO))}))
    (dst / "PREP_DONE").touch()
    logger.info(f"wrote {dst} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    if sys.argv[1] == "base":
        base()
    else:
        prep(sys.argv[2], int(sys.argv[3]))
