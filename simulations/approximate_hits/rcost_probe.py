"""Cost of a DiskANN query by deep-list length R: single-client latency and disk reads per query.

Same queries and setup as scripts/prep/alone.py (search list L and beam from diskann.json targets["0.95"], the base node cache,
every --sample-every-th request of stream[w:], --warm untimed requests first, a pause before each search). Configurations:
  normal  k = 10 at complexity L
  deep<R> k = R at complexity max(L, R)           for each R in --r-list
Reads per query: the process's read_bytes (/proc/self/io, 4096 B per read) around each search, outside the latency timer; the
host's block-device read bytes (/proc/diskstats) are recorded as a cross-check (equal on a quiet machine).
Writes <out>/rcost.json (per-configuration summaries) and <out>/perquery.npz (latency s, self and host reads per query).
Run from the repository root with the DiskANN environment on a quiet machine."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))
from simulations.approximate_hits.timing_env import _disk_bytes, add_args, make_guard  # noqa: E402

RES = Path("simulations/approximate_hits/results")
SECTOR = 4096


def self_read_bytes() -> int:
    with open("/proc/self/io") as f:
        for line in f:
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    raise RuntimeError("no read_bytes in /proc/self/io")


def measure(ix, xs, k, complexity, beam, gap_ms):
    lat = np.empty(len(xs))
    own = np.empty(len(xs))
    host = np.empty(len(xs))
    for i, x in enumerate(xs):
        if gap_ms:
            time.sleep(gap_ms / 1000)
        o0, h0 = self_read_bytes(), _disk_bytes()[0]
        t0 = time.perf_counter()
        ix.search(x, k_neighbors=k, complexity=complexity, beam_width=beam)
        lat[i] = time.perf_counter() - t0
        own[i] = (self_read_bytes() - o0) / SECTOR
        host[i] = (_disk_bytes()[0] - h0) / SECTOR
    return lat, own, host


def stats(lat, own, host):
    return {"n": int(len(lat)), "mean_ms": float(lat.mean() * 1e3), "p50_ms": float(np.percentile(lat, 50) * 1e3),
            "p99_ms": float(np.percentile(lat, 99) * 1e3), "reads_mean": float(own.mean()),
            "reads_p50": float(np.percentile(own, 50)), "reads_p99": float(np.percentile(own, 99)),
            "host_reads_mean": float(host.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--stream", default="trace")
    ap.add_argument("--nodes", type=int, required=True)
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--r-list", type=int, nargs="+", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--gap-ms", type=float, default=10.0)
    ap.add_argument("--sample-every", type=int, default=50)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--out", required=True)
    add_args(ap)
    a = ap.parse_args()
    guard = make_guard(a)
    guard.start()
    from simulations.approximate_hits.eval_timing import open_diskann
    from simulations.approximate_hits.prep_io import load_prep

    prep = Path(a.prep)
    _, q, _, _ = load_prep(prep)
    stream = np.load(prep / "streams.npz")[a.stream]
    w = min(20000, len(stream) // 5)
    bk = json.loads((RES / "backends" / prep.name / "diskann.json").read_text())
    target = bk["targets"]["0.95"]
    L = int(target["effort"])
    beam = int(target.get("beam", bk.get("beam", 2)))
    index = a.index_dir or bk.get("index_dir")
    req = np.asarray(stream[w:], dtype=np.int64)
    timed = np.flatnonzero((np.arange(len(req)) % a.sample_every) == 0)
    dtype = np.int8 if prep.name.startswith("spacev") else np.float32
    xq = np.ascontiguousarray(q[req[timed]].astype(dtype))
    warm = np.ascontiguousarray(q[np.asarray(stream[max(0, w - a.warm):w], dtype=np.int64)].astype(dtype))
    ix = open_diskann(index, a.nodes)
    configs = [("normal", a.k, L)] + [(f"deep{r}", r, max(L, r)) for r in a.r_list]
    result = {"prep": prep.name, "stream": a.stream, "search_list": L, "beam": beam, "index": index, "sector_bytes": SECTOR,
              "node_cache": {"nodes": a.nodes}, "sample_every": a.sample_every, "gap_ms": a.gap_ms, "n_timed": int(len(timed)),
              "configs": {}}
    arrays = {}
    for name, k, complexity in configs:
        measure(ix, warm, k, complexity, beam, a.gap_ms)
        lat, own, host = measure(ix, xq, k, complexity, beam, a.gap_ms)
        result["configs"][name] = {"k": k, "complexity": complexity, **stats(lat, own, host)}
        arrays.update({f"{name}_lat": lat, f"{name}_reads": own, f"{name}_host_reads": host})
        print(f"{prep.name} {name}: k {k} L {complexity} mean {lat.mean() * 1e3:.2f} ms reads {own.mean():.1f}", flush=True)
    guard.stop()
    result["environment"] = guard.report()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "perquery.npz", **arrays)
    (out / "rcost.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
