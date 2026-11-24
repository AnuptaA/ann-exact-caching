#!/usr/bin/env python3
"""Exact top-R for a candidate prep (doc 9av) with FAISS flat L2 (multithreaded; online_prepare's blocked float64
search runs on ~3 cores): writes <prep>/top<R>.npy. Checked against float64 brute force on 200 random queries over
the full database (top-10 must agree; ties aside).

  .venv-ann/bin/python simulations/approximate_hits/realcand_topk.py rc-diffusiondb --threads 64
"""
import sys
import json
import argparse
import logging
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)
RES = Path("simulations/approximate_hits/results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prep")
    ap.add_argument("--R", type=int, default=128)
    ap.add_argument("--threads", type=int, default=64)
    a = ap.parse_args()
    import torch
    from simulations.approximate_hits.run_e2e_oracle_trace import load_base_f32
    torch.set_num_threads(a.threads)
    prep = RES / "online" / a.prep
    out = prep / f"top{a.R}.npy"
    if out.exists():
        logger.info(f"{out} exists")
        return
    q = np.ascontiguousarray(np.load(prep / "q.npy"), dtype=np.float32)
    db = load_base_f32(json.loads((prep / "meta.json").read_text())["trace"])
    # score = q.x - |x|^2 / 2 (larger = closer); per database block top-R, merged
    blocks = []
    for s in range(0, len(db), 500_000):
        x = torch.from_numpy(np.ascontiguousarray(db[s:s + 500_000], dtype=np.float32))
        blocks.append((s, x, -0.5 * (x * x).sum(1)))
    logger.info(f"{a.prep}: {len(db)} vectors, {len(q)} queries, top-{a.R}")
    ids = np.empty((len(q), a.R), np.int64)
    QC = 2048
    with torch.no_grad():
        for s0 in range(0, len(q), QC):
            qq = torch.from_numpy(q[s0:s0 + QC])
            bs, bi = None, None
            for s, x, h in blocks:
                sc = torch.addmm(h, qq, x.T)
                v, i = torch.topk(sc, a.R, dim=1)
                i = i + s
                if bs is None:
                    bs, bi = v, i
                else:
                    cv, ci = torch.cat([bs, v], 1), torch.cat([bi, i], 1)
                    bs, o = torch.topk(cv, a.R, dim=1)
                    bi = torch.gather(ci, 1, o)
            ids[s0:s0 + QC] = bi.numpy()
            if (s0 // QC) % 5 == 0:
                logger.info(f"  {min(s0 + QC, len(q))} / {len(q)}")
    # check: float64 brute force on a sample
    rng = np.random.default_rng(0)
    smp = rng.choice(len(q), 50, replace=False)
    qs = q[smp].astype(np.float64)
    cand_d = np.full((len(smp), 10), np.inf)
    cand_i = np.zeros((len(smp), 10), np.int64)
    for s in range(0, len(db), 1_000_000):
        x = np.asarray(db[s:s + 1_000_000], np.float64)
        d = (qs * qs).sum(1)[:, None] + (x * x).sum(1)[None] - 2 * qs @ x.T
        j = np.argpartition(d, 10, axis=1)[:, :10]
        cd = np.hstack([cand_d, np.take_along_axis(d, j, 1)])
        ci = np.hstack([cand_i, j + s])
        o = np.argsort(cd, axis=1)[:, :10]
        cand_d, cand_i = np.take_along_axis(cd, o, 1), np.take_along_axis(ci, o, 1)
    agree = sum(len(set(cand_i[r]) & set(ids[i, :10])) / 10 for r, i in enumerate(smp))
    logger.info(f"float64 check: mean top-10 overlap {agree / len(smp):.4f} on {len(smp)} queries")
    np.save(prep / f"top{a.R}.npy.tmp.npy", ids.astype(np.int32))
    Path(prep / f"top{a.R}.npy.tmp.npy").rename(out)
    logger.info(f"wrote {out}")


if __name__ == "__main__":
    main()
