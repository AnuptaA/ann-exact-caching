#!/usr/bin/env python3
"""Product quantizer with LanceDB's IVF_PQ settings, written in DiskANN's PQ file format so that --core-shell-code pq can use it.

LanceDB keeps its PQ codes in the in-memory index cache, so ReCal could use them as shell samples (a 4-byte id per sample).
The simulator reads the codes from a folder with ann_pq_pivots.bin and ann_pq_compressed.bin (hit_table_aug5.load_pq). The
quantizer here is trained like LanceDB's: num_sub_vectors chunks of padded_dim / num_sub_vectors dimensions, 256 centroids per
chunk, no centering. It is a global quantizer on the vectors themselves; LanceDB quantizes residuals to the IVF centroid.

  python3 simulations/approximate_hits/lance_pq.py --cell spacev-aker-0.6 --out results/backends/spacev-aker-0.6-lancepq
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.cluster import KMeans

# index.json / load.json of each LanceDB table (num_sub_vectors, padded dimension)
LANCE_PQ = {
    "spacev": (28, 112),
    "triviaqa": (392, 784),
    "rc-diffusiondb": (256, 512),
    "medrag-ip-100k": (196, 784),
}
BLOCK = 200000


def family(cell: str) -> str:
    return "spacev" if cell.startswith("spacev") else "triviaqa" if cell.startswith("triviaqa") else cell


def chunk_offsets(dim: int, nsv: int, padded: int) -> np.ndarray:
    width = padded // nsv
    return np.array(list(range(0, dim, width)) + [dim], dtype=np.int64)


def train(db, offsets: np.ndarray, train_n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(db), min(train_n, len(db)), replace=False))
    sample = np.asarray(db[idx], dtype=np.float32)
    pivots = np.zeros((256, sample.shape[1]), dtype=np.float32)
    for a, b in zip(offsets[:-1], offsets[1:]):
        km = KMeans(n_clusters=256, n_init=1, max_iter=25, random_state=seed).fit(sample[:, a:b])
        pivots[:, a:b] = km.cluster_centers_
    return pivots


def encode(db, pivots: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    codes = np.zeros((len(db), len(offsets) - 1), dtype=np.uint8)
    for lo in range(0, len(db), BLOCK):
        x = np.asarray(db[lo:lo + BLOCK], dtype=np.float32)
        for j, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
            c = pivots[:, a:b]
            codes[lo:lo + BLOCK, j] = np.argmax(x[:, a:b] @ c.T - 0.5 * (c * c).sum(axis=1), axis=1)
    return codes


def write_pq(out: Path, pivots: np.ndarray, offsets: np.ndarray, codes: np.ndarray) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sections = [pivots.astype(np.float32), np.zeros((pivots.shape[1], 1), np.float32), offsets.astype(np.uint32).reshape(-1, 1)]
    body, positions, pos = [], [], 8 + 8 * len(sections)
    for s in sections:
        raw = np.array(s.shape, dtype=np.int32).tobytes() + np.ascontiguousarray(s).tobytes()
        positions.append(pos)
        pos += len(raw)
        body.append(raw)
    head = np.array([len(sections), 1], dtype=np.int32).tobytes() + np.array(positions, dtype=np.uint64).tobytes()
    (out / "ann_pq_pivots.bin").write_bytes(head + b"".join(body))
    with open(out / "ann_pq_compressed.bin", "wb") as f:
        f.write(np.array(codes.shape, dtype=np.int32).tobytes())
        codes.tofile(f)


def build(db, nsv: int, padded: int, out: Path, train_n: int = 100000, seed: int = 0) -> dict:
    offsets = chunk_offsets(db.shape[1], nsv, padded)
    pivots = train(db, offsets, train_n, seed)
    codes = encode(db, pivots, offsets)
    write_pq(out, pivots, offsets, codes)
    info = dict(n=int(len(db)), dim=int(db.shape[1]), chunks=int(len(offsets) - 1), num_sub_vectors=nsv, padded_dim=padded,
                train_n=int(min(train_n, len(db))), seed=seed)
    (out / "lance_pq.json").write_text(json.dumps(info, indent=1))
    return info


def load_db(cell: str, res: str):
    from simulations.approximate_hits.online_sim import load
    D, _ = load(f"{res}/online/{cell}", SimpleNamespace(R=10, data_change="none", n_db=None))
    return D["db"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", default="simulations/approximate_hits/results")
    ap.add_argument("--train-n", type=int, default=100000)
    a = ap.parse_args()
    nsv, padded = LANCE_PQ[family(a.cell)]
    print(json.dumps(build(load_db(a.cell, a.res), nsv, padded, Path(a.out), a.train_n)), flush=True)


if __name__ == "__main__":
    main()
