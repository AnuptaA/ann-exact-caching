#!/usr/bin/env python3
"""Refinement round of the deterministic QVCache tuning (after qv_det_tune.py's fixed grid), per cell, on the same stream prefix:
  A  where the grid's retention crosses 0.9 along D (same mini / p / regions), bisect between the last D that meets it and the next
     (3 points); where every D meets it, extend D upward (0.5, 1.0); where none does, add finer regions;
     plus intermediate region grids (24x12, 32x8, 16x16, 48x16) at D in {0, 0.025, 0.05, 0.15}.
  L  the two best settings by prefix hit rate with retention >= 0.9: search list of the cache's own index 256 and 512 (default 128).
Round A and L run as two job lists (L needs A's results).

  QV_DIR=... QV_RES=qvcache_det QV_PCA_SAMPLE_RATE=10 QV_CPUSET=60-95 python3 simulations/approximate_hits/qv_det_refine.py CELL ... [--workers 20]
"""
import os
import sys
import json
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).parent))
import qv_bytes                                                    # noqa: E402
import qv_charge                                                   # noqa: E402
import qv_sweep                                                    # noqa: E402
from qv_sweep import RES, _run, tag                                # noqa: E402

TARGET = 0.9
Q = int(os.environ.get("QV_PREFIX_Q", 40000))       # stage-1 prefix; must match qv_det_tune.py --max-queries


def load_runs(w, b):
    out = []
    for f in sorted((RES / w / f"b{b}" / "runs").glob(f"*_q{Q}.json")):
        if f.name.startswith(("full_", "timed_")):
            continue
        r = json.loads(f.read_text())
        out.append(r)
    return out


def job(w, b, D, m, p, dims, bk, L=128, strat="SEQUENTIAL_LRU_ADAPTIVE", cap=0):
    """The job tuple, or None when the setting's charge leaves no room for points (QV_CHARGE_REGIONS)."""
    try:
        charge = qv_charge.charge_args(w, b, dims, bk, cap)
    except qv_bytes.InfeasibleBudget:
        return None
    name = tag(D, m, p, dims, bk, cap) + (f"_L{L}" if L != 128 else "") + ("_" + strat if strat != "SEQUENTIAL_LRU_ADAPTIVE" else "") + f"_q{Q}"
    return (w, b, name, ["--D", str(D), "--mini", str(m), "--p", str(p), "--pca-dim", str(dims), "--buckets", str(bk),
                         "--memory-L", str(L), "--strategy", strat, "--max-queries", str(Q), "--det"]
            + charge + (["--max-regions", str(cap)] if cap else []))


def cap_of(args):
    return int(args.get("max_regions") or 0)


def round_a(w, b):
    rs = load_runs(w, b)
    jobs, seen = [], {(r["args"]["D"], r["args"]["mini"], r["args"]["p"], r["args"]["pca_dim"], r["args"]["buckets"], cap_of(r["args"])) for r in rs}
    series = {}
    for r in rs:
        a = r["args"]
        series.setdefault((a["mini"], a["p"], a["pca_dim"], a["buckets"], cap_of(a)), []).append((a["D"], r["retention"]))
    for (m, p, dims, bk, cap), pts in series.items():
        pts.sort()
        ok = [d for d, ret in pts if ret >= TARGET]
        if len(pts) < 3 or m != 2:                    # m = 4 behaves like m = 2 in the grid
            continue
        if not ok:
            continue
        if len(ok) == len(pts):                       # every D meets the target: go up
            new = [0.5, 1.0]
        else:
            lo = max(ok)
            hi = min([d for d, ret in pts if d > lo and ret < TARGET], default=None)
            new = [] if hi is None else [round(lo + (hi - lo) * f, 4) for f in (0.25, 0.5, 0.75)]
            if lo == 0.0 and hi is not None:
                new += [round(hi * f, 4) for f in (0.1, 0.2)]
        for D in new:
            if (D, m, p, dims, bk, cap) not in seen:
                seen.add((D, m, p, dims, bk, cap))
                jobs.append(job(w, b, D, m, p, dims, bk, cap=cap))
    for dims, bk in ((64, 8), (16, 32), (16, 64)):                     # the paper's sensitivity axes (d_reduced at 8 buckets, buckets at d 16)
        for D in (0.0, 0.05):
            if (D, 2, 0.5, dims, bk, 0) not in seen:
                seen.add((D, 2, 0.5, dims, bk, 0))
                jobs.append(job(w, b, D, 2, 0.5, dims, bk))
    for dims, bk in ((24, 12), (32, 8)):                               # intermediate region grids
        for D in (0.0, 0.05):
            if (D, 2, 0.5, dims, bk, 0) not in seen:
                seen.add((D, 2, 0.5, dims, bk, 0))
                jobs.append(job(w, b, D, 2, 0.5, dims, bk))
    for dims, bk in ((32, 16), (64, 32)):                    # conservative end: finest regions, D <= 0
        for D in (-0.05, -0.02, 0.0):
            if (D, 2, 0.5, dims, bk, 0) not in seen:
                seen.add((D, 2, 0.5, dims, bk, 0))
                jobs.append(job(w, b, D, 2, 0.5, dims, bk))
    return jobs


def round_l(w, b):
    rs = [r for r in load_runs(w, b) if r["retention"] >= TARGET and r["args"].get("memory_L", 128) == 128 and r["args"].get("strategy", "SEQUENTIAL_LRU_ADAPTIVE") == "SEQUENTIAL_LRU_ADAPTIVE"]
    rs.sort(key=lambda r: -r["hit_rate"])
    jobs = []
    for r in rs[:2]:
        a = r["args"]
        for L in (32, 256, 512):                      # the repo's benchmark script uses 32, its README 128
            jobs.append(job(w, b, a["D"], a["mini"], a["p"], a["pca_dim"], a["buckets"], L, cap=cap_of(a)))
        jobs.append(job(w, b, a["D"], a["mini"], a["p"], a["pca_dim"], a["buckets"], 128, "SEQUENTIAL_ALL", cap=cap_of(a)))   # the paper's EXHAUSTIVE strategy
    return jobs


def main():
    global TARGET
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--target", type=float, default=0.9, help="11-27, T sweep: bisect D at this retention target's crossing "
                    "(runs are per setting, shared across targets)")
    ap.add_argument("--passes", type=int, default=1, help="rounds of bisection along D (each adds 3 points per series)")
    a = ap.parse_args()
    TARGET = a.target
    for rnd in [round_a] * a.passes + [round_l]:
        jobs = [j for c in a.cells for j in rnd(*c.split(":")) if j is not None]
        print(rnd.__name__, len(jobs), "jobs", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda j: _run(*j), jobs))
    if not qv_sweep.summary(a.cells):
        sys.exit("no QVCache runs finished")


if __name__ == "__main__":
    main()
