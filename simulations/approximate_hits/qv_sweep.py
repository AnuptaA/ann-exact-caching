#!/usr/bin/env python3
"""Parameter sweep of the authors' QVCache on our cells (qv_real.py in the qvcache-vldb26 image), several containers at once.
Per cell the setting with the highest hit rate whose mean retention of served requests is >= the target (0.9) is the one we report,
as for every baseline in the headline plot.

  python3 simulations/approximate_hits/qv_sweep.py medrag-ip:0.001 ... [--workers 24] [--D 0 0.05 0.1] [--mini 2 4 8] [--p 0.9]
  python3 simulations/approximate_hits/qv_sweep.py --summary medrag-ip:0.001 ...
"""
import json
import argparse
import itertools
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import os
REPO = Path(os.environ.get("RECAL_REPO", Path(__file__).resolve().parents[2]))
QV = Path(os.environ.get("QV_DIR", Path.home() / "third_party" / "qvcache-det"))
RES = REPO / "simulations/approximate_hits/results" / os.environ.get("QV_RES", "qvcache_real")


def run(w, b, name, extra):
    return _run(w, b, name, extra)


def _run(w, b, name, extra):
    out = RES / w / f"b{b}" / "runs"
    if (out / f"{name}.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    cell = RES / w / f"b{b}"
    cmd = ["docker", "run", "--rm"] + (["--cpuset-cpus", os.environ["QV_CPUSET"]] if os.environ.get("QV_CPUSET") else []) + (["-e", "QV_PCA_SAMPLE_RATE=" + os.environ["QV_PCA_SAMPLE_RATE"]] if os.environ.get("QV_PCA_SAMPLE_RATE") else []) + [ "--network", "none", "--user", f"{__import__('os').getuid()}:{__import__('os').getgid()}", "-v", f"{QV}:/qv", "-v", f"{REPO}:/ann:ro", "-v", f"{cell}:/out",
           "-w", "/out", "qvcache-vldb26", "python3.10", "/ann/simulations/approximate_hits/qv_real.py", "--cell", "/out/cell.json",
           "--out", f"/out/runs/{name}.json"] + extra
    with open(out / f"{name}.log", "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)


def tag(D, m, p, dims, bk, cap=0):
    """Run name of a setting; cap is max_regions (0: no cap, the name is unchanged)."""
    return f"D{D:g}_m{m}_p{p:g}_r{dims}x{bk}" + (f"_c{cap}" if cap else "")


def summary(cells, target=0.9):
    """Print the best run per cell; return False if any cell has no runs."""
    complete = True
    for c in cells:
        w, b = c.split(":")
        best, n = None, 0
        for f in sorted((RES / w / f"b{b}" / "runs").glob("*.json")):
            if f.name.endswith(".perq.json"):
                continue
            r = json.loads(f.read_text())
            n += 1
            if r["retention"] >= target and (best is None or r["hit_rate"] > best[1]["hit_rate"]):
                best = (f.stem, r)
        print(f"{w:18s} {b:7s} {n:3d} runs | best meeting {target}: " +
              (f"hit {100 * best[1]['hit_rate']:.1f}% ret {best[1]['retention']:.3f} ({best[0]})" if best else "none"))
        complete = complete and n > 0
    return complete


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--D", type=float, nargs="*", default=[0.0, 0.025, 0.05, 0.1, 0.15, 0.25])
    ap.add_argument("--mini", type=int, nargs="*", default=[2, 4, 8])
    ap.add_argument("--p", type=float, nargs="*", default=[0.9])
    ap.add_argument("--pca", type=int, nargs="*", default=[16])
    ap.add_argument("--buckets", type=int, nargs="*", default=[8])
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--max-queries", type=int, default=0, help="stage 1: a prefix of the stream (the run names get a _q<N> suffix)")
    ap.add_argument("--settle-ms", type=float, default=10.0)
    a = ap.parse_args()
    if a.summary:
        return summary(a.cells)
    jobs = []
    for c in a.cells:
        w, b = c.split(":")
        for D, m, p, dims, bk in itertools.product(a.D, a.mini, a.p, a.pca, a.buckets):
            extra = ["--D", str(D), "--mini", str(m), "--p", str(p), "--pca-dim", str(dims), "--buckets", str(bk), "--settle-ms", str(a.settle_ms)]
            name = tag(D, m, p, dims, bk)
            if a.max_queries:
                extra += ["--max-queries", str(a.max_queries)]
                name += f"_q{a.max_queries}"
            jobs.append((w, b, name, extra))
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: run(*j), jobs))
    summary(a.cells)


if __name__ == "__main__":
    main()
