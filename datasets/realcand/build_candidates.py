#!/usr/bin/env python3
"""Candidate replacement workloads for TripClick (doc 9av): real query sets, shuffled (no Zipf, no rewording), over
~10M-vector corpora searched with the encoder built for that pairing. Writes the simulator's trace format into
datasets/aker/ (a database file and a request file; run_e2e_oracle_trace.WORKLOADS["rc-<name>"]), so
online_prepare.py, online_sim.py and the Aker / QVCache harnesses run on them unchanged.

  name         requests (real, shuffled once with seed 0)                       corpus
  diffusiondb  100k consecutive prompt submissions (11 h, datasets/realcand/      LAION-10M, CLIP ViT-B/32 (cosine)
               diffusiondb), CLIP ViT-B/32 text encoder
  wildchat     100k consecutive English first turns, DPR_web question encoder   SPHERE-10M, DPR_web (inner product)
  nq           Natural Questions (nq_open train + validation, 91.5k real        SPHERE-10M, DPR_web (inner product)
               Google queries), DPR_web question encoder
  t2i          Yandex Text-to-Image: the 100k public real text queries           first 10M of the 1B Yandex image
                                                                                embeddings (inner product)
  msmarco      MS MARCO passage ranking: 100k of the 503k real Bing train        the 8.8M MS MARCO passages, Cohere
               queries (uniform sample, seed 0), Cohere embed-english-v3        embed-english-v3 (BEIR release)

Identical query texts get bit-identical vectors (the first occurrence's), so exact repeats are exact. Inner-product
spaces get the SPHERE transform (database + sqrt(M^2 - |x|^2), queries + 0; make_sphere_ip_transform.py).

  .venv/bin/python datasets/realcand/build_candidates.py <name>
"""
import os
import sys
import json
import argparse
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)
D = Path("datasets/realcand")
AKER = Path("datasets/aker")
BLOCK = 500_000


def norm_text(s):
    return " ".join(str(s).lower().split())


def canon(texts, q):
    """Every request's vector = its text's first occurrence's vector (encoders are not bit-stable across batches)."""
    first, idx = {}, np.empty(len(texts), np.int64)
    for i, t in enumerate(texts):
        idx[i] = first.setdefault(norm_text(t), i)
    return q[idx]


def ip_base(src_iter, n, d, out_name):
    """Inner-product -> Euclidean database: two passes over (offset, block) chunks."""
    if (AKER / out_name).exists():
        return json.loads((AKER / out_name.replace(".npy", ".json")).read_text())
    sq = np.empty(n, np.float64)
    for off, x in src_iter():
        x = np.asarray(x, np.float64)
        sq[off:off + len(x)] = np.einsum("ij,ij->i", x, x)
    m2 = float(sq.max())
    stats = {"n": n, "dim": d, "M": float(np.sqrt(m2)), "norm_min": float(np.sqrt(sq.min())),
             "norm_median": float(np.sqrt(np.median(sq))), "norm_max": float(np.sqrt(m2))}
    logger.info(json.dumps(stats))
    tmp = AKER / (out_name + ".tmp")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, d + 1))
    for off, x in src_iter():
        out[off:off + len(x), :d] = x
        out[off:off + len(x), d] = np.sqrt(np.maximum(m2 - sq[off:off + len(x)], 0.0))
    out.flush()
    del out
    os.replace(tmp, AKER / out_name)
    link = AKER / out_name.replace(".npy", "-f32.npy")
    if not link.exists():
        link.symlink_to(out_name)
    (AKER / out_name.replace(".npy", ".json")).write_text(json.dumps(stats, indent=1))
    return stats


def plain_base(src_iter, n, d, out_name):
    """Unit-norm database (cosine = Euclidean ranking): float32 copy."""
    if (AKER / out_name).exists():
        return
    tmp = AKER / (out_name + ".tmp")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, d))
    for off, x in src_iter():
        out[off:off + len(x)] = x
    out.flush()
    del out
    os.replace(tmp, AKER / out_name)
    link = AKER / out_name.replace(".npy", "-f32.npy")
    if not link.exists():
        link.symlink_to(out_name)


def read_fbin(path, mmap=True):
    n, d = np.fromfile(path, dtype=np.int32, count=2)
    nbytes = os.path.getsize(path) - 8
    n = min(int(n), nbytes // (4 * int(d)))
    return np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(n, int(d)))


def dpr_encode(texts, threads=16):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(threads)
    path = str(Path.home() / "third_party/sphere/dpr_web_question_encoder")
    tok, m = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).eval()
    order = np.argsort([len(t) for t in texts], kind="stable")
    out = np.empty((len(texts), m.config.hidden_size), np.float32)
    with torch.no_grad():
        for b in range(0, len(texts), 128):
            idx = order[b:b + 128]
            t = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=256, return_tensors="pt")
            out[idx] = m(**t).last_hidden_state[:, 0].numpy()
            if (b // 128) % 100 == 0:
                logger.info(f"encoded {b + len(idx)} / {len(texts)}")
    return out


def sphere_chunks():
    X = np.load(AKER / "sphere-10m-f32.npy", mmap_mode="r")
    for s in range(0, len(X), BLOCK):
        yield s, X[s:s + BLOCK]


def laion_chunks():
    off = 0
    for f in sorted((D / "laion10m" / "data_vectors").glob("shard_*.npz")):
        x = np.load(f)["embeddings"].astype(np.float32)
        yield off, x
        off += len(x)


def msmarco_chunks():
    import pyarrow.parquet as pq
    off = 0
    for f in sorted((D / "msmarco" / "hf" / "msmarco" / "corpus").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for rb in pf.iter_batches(batch_size=200_000, columns=["emb"]):
            col = rb.column(0)
            x = col.flatten().to_numpy().astype(np.float32).reshape(len(rb), -1)
            yield off, x
            off += len(x)


def build(name, a):
    rng = np.random.default_rng(0)
    info = {"name": name}
    if name in ("diffusiondb", "wildchat"):
        r = json.loads((D / name / "requests.json").read_text())
        q = canon(r["text"], np.load(D / name / "q.npy").astype(np.float32))
        info.update(requests=len(q), window_start=r["start"], window_hours=(r["t"][-1] - r["t"][0]) / 3600)
    elif name == "nq":
        rows = json.loads((D / "nq" / "nq_open.json").read_text())
        texts = [x["q"] for x in rows]
        f = D / "nq" / "q.npy"
        if not f.exists():
            np.save(f, dpr_encode(texts, a.threads))
        q = canon(texts, np.load(f))
        info.update(requests=len(q))
    elif name == "t2i":
        q = np.array(read_fbin(D / "t2i" / "query.public.100K.fbin"), dtype=np.float32)
        info.update(requests=len(q), source="query.public.100K.fbin")
    elif name == "msmarco":
        import pyarrow.parquet as pq
        t = pq.read_table(D / "msmarco" / "hf" / "msmarco" / "queries" / "train.parquet")
        pick = np.sort(rng.choice(t.num_rows, size=min(100_000, t.num_rows), replace=False))
        t = t.take(pick)
        texts = t.column("text").to_pylist()
        emb = t.column("emb").combine_chunks()
        q = canon(texts, emb.flatten().to_numpy().astype(np.float32).reshape(len(texts), -1))
        info.update(requests=len(q), pool=502939, ids=t.column("_id").to_pylist()[:5])
        (D / "msmarco" / "picked_ids.json").write_text(json.dumps(t.column("_id").to_pylist()))
    # database
    if name == "diffusiondb":
        n = int(np.load(D / "laion10m" / "data_vectors" / "manifest.npz")["total_passages"])
        plain_base(laion_chunks, n, 512, "rc-laion-10m.npy")
        base = "rc-laion-10m.npy"
    elif name in ("wildchat", "nq"):
        q = np.concatenate([q, np.zeros((len(q), 1), np.float32)], axis=1)
        base = "sphere-ip-10m.npy"
    elif name == "t2i":
        X = read_fbin(D / "t2i" / "base.10M.fbin")
        ip_base(lambda: ((s, X[s:s + BLOCK]) for s in range(0, len(X), BLOCK)), len(X), X.shape[1], "rc-t2i-ip-10m.npy")
        q = np.concatenate([q, np.zeros((len(q), 1), np.float32)], axis=1)
        base = "rc-t2i-ip-10m.npy"
    elif name == "msmarco":
        n = sum(__import__("pyarrow.parquet", fromlist=["x"]).ParquetFile(f).metadata.num_rows
                for f in sorted((D / "msmarco" / "hf" / "msmarco" / "corpus").glob("*.parquet")))
        ip_base(msmarco_chunks, n, q.shape[1], "rc-msmarco-ip-9m.npy")
        q = np.concatenate([q, np.zeros((len(q), 1), np.float32)], axis=1)
        base = "rc-msmarco-ip-9m.npy"
    perm = rng.permutation(len(q))
    np.save(AKER / f"rc-{name}-requests.npy", np.ascontiguousarray(q[perm]))
    np.save(D / name / "shuffle_perm.npy", perm)
    info.update(base=base, distinct=int(len(np.unique(q, axis=0))))
    (D / name / "build.json").write_text(json.dumps(info, indent=1))
    logger.info(json.dumps(info))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["diffusiondb", "wildchat", "nq", "t2i", "msmarco"])
    ap.add_argument("--threads", type=int, default=16)
    build(ap.parse_args().name, ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
