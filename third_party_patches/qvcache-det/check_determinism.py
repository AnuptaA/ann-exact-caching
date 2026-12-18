"""Runs a small synthetic stream through qv_real.py --det twice and compares hits and retention per request.
Needs Docker and the image from build.sh.   python3 check_determinism.py [--qv-dir DIR] [--n 6000]"""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def make_cell(work: Path, n_db: int, n_queries: int, n_requests: int, dim: int, k: int) -> None:
    rng = np.random.default_rng(1)
    centers = rng.normal(size=(40, dim)).astype(np.float32)
    db = (centers[rng.integers(0, 40, n_db)] + 0.3 * rng.normal(size=(n_db, dim))).astype(np.float32)
    q = (centers[rng.integers(0, 40, n_queries)] + 0.3 * rng.normal(size=(n_queries, dim))).astype(np.float32)
    dist = (q ** 2).sum(axis=1)[:, None] + (db ** 2).sum(axis=1)[None, :] - 2.0 * q @ db.T
    top = np.argsort(dist, axis=1)[:, :k]
    stream = rng.zipf(1.3, n_requests) % n_queries
    for name, arr in (("db", db), ("q", q), ("top", top), ("stream", stream)):
        np.save(work / f"{name}.npy", arr)
    cell = {name: str(work / f"{name}.npy") for name in ("db", "q", "top", "stream")}
    cell.update(k=k, warmup=n_requests // 5, budget=n_db // 10)
    (work / "cell.json").write_text(json.dumps(cell))


def run(work: Path, qv_dir: Path, name: str) -> dict:
    cmd = ["docker", "run", "--rm", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
           "-e", "QV_PCA_SAMPLE_RATE=10", "-v", f"{qv_dir}:/qv", "-v", f"{REPO}:/ann:ro", "-v", f"{work}:/out", "-w", "/out",
           "qvcache-vldb26", "python3.10", "/ann/simulations/approximate_hits/qv_real.py", "--cell", "/out/cell.json",
           "--out", f"/out/{name}.json", "--det", "--D", "0.1", "--mini", "2", "--pca-dim", "8", "--buckets", "4"]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        print(f"run {name} failed with exit code {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
        raise SystemExit(2)
    perq = np.load(work / f"{name}.perq.npz")
    return dict(hits=perq["hits"], ret=perq["ret"], result=json.loads((work / f"{name}.json").read_text()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qv-dir", default=str(Path.home() / "third_party" / "qvcache-det"))
    ap.add_argument("--n", type=int, default=6000)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        make_cell(work, n_db=4000, n_queries=1500, n_requests=args.n, dim=16, k=10)
        a, b = (run(work, Path(args.qv_dir), name) for name in ("a", "b"))
    same_hits = bool((a["hits"] == b["hits"]).all())
    same_ret = bool(np.allclose(a["ret"], b["ret"]))
    print(f"hit rate {a['result']['hit_rate']:.4f} / {b['result']['hit_rate']:.4f}; same hits: {same_hits}; same retention: {same_ret}")
    raise SystemExit(0 if same_hits and same_ret else 1)


if __name__ == "__main__":
    main()
