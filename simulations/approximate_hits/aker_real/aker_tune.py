#!/usr/bin/env python3
"""Tuning of the authors' Aker to a retention target by bracketing and bisection (11-26 audit), per cell, on the full stream
(a run takes seconds to a minute on one core; no train / test split, as for every baseline: best setting picked after the fact).

Two modes, kept apart in the results (the reported point is the better one at retention >= 0.9, with its mode named):
  prox   Proximity+ (the paper's baseline: one fixed global squared-L2 threshold = f x median squared NN distance), reserve D = 0
         (the reserve only matters under data inserts; earlier runs used 5, which makes each entry hold 15 vectors instead of 10)
  init   Aker's own adaptive per-entry thresholds, with the initial value exposed (build_init.sh: threshold = min_distance x g,
         the authors' code hard-codes g = 1/4), alpha_T in {0.1, 0.25, 0.5} (alpha_L = 1.1, the paper's default), reserve 0
For each series (prox; init x alpha_T) the knob (f or g) is run on a log grid, then two rounds of bisection (3 points each)
between the largest value that meets the target and the next larger one that does not.

  python3 simulations/approximate_hits/aker_real/aker_tune.py spacev-aker-0.6:0.01 ... [--workers 8] [--first-core 0]
  python3 simulations/approximate_hits/aker_real/aker_tune.py --summary CELL ...
  11-27, sweep of the target T: --target 0.8 --rounds 4 [--no-pin] (same result folder; the runs are per setting)
"""
import os
import re
import json
import argparse
import threading
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

REPO = Path("/local/home/jialind/ann-exact-caching")
RES = REPO / "simulations/approximate_hits/results"
OUT = RES / "aker_v2"
PY = ".venv-ann/bin/python"
HOME = Path.home()
B = f"{HOME}/third_party/boost-install/lib:{HOME}/third_party/faiss-install/lib64"
TARGET = 0.9
ROUNDS = 3
NO_PIN = False
K = 10
PROX_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]
INIT_GRID = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25]
ALPHA_T = [0.25, 0.1, 0.5]


def tag(series, x):
    return f"{series}_{x:g}"


def run_one(prep, b, series, x, core):
    """series: 'prox' or 'init_at<alpha_T>'."""
    out = OUT / prep / f"trace_b{b}"
    t = tag(series, x)
    f = out / f"{t}.json"
    if f.exists():
        return
    (out / "logs").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(REPO))
    common = [PY, "-u", "simulations/approximate_hits/aker_real/eval_aker_real.py", "--prep",
              f"simulations/approximate_hits/results/online/{prep}", "--budget", str(b), "--delta", "0", "--stream", "trace", "--out", str(f),
              "--k", str(K)]
    if series == "prox":
        env["LD_LIBRARY_PATH"] = f"{HOME}/third_party/aker_prox/build/lib:{B}"
        cmd = common + ["--prox-frac", str(x)]
    else:
        at = float(series.split("at")[1])
        env["LD_LIBRARY_PATH"] = f"{HOME}/third_party/aker_init/build/lib:{B}"
        env["AKER_SHIM"] = "libakershim_init.so"
        env["AKER_INIT_FRAC"] = str(x)
        cmd = common + ["--alpha-tighten", str(at), "--alpha-loosen", "1.1"]
    cmd = (["nice", "-n", "19"] if NO_PIN else ["taskset", "-c", str(core)]) + cmd
    with open(out / "logs" / f"{t}.txt", "w") as lf:
        subprocess.run(cmd, cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT)


def result(prep, b, series, x):
    f = OUT / prep / f"trace_b{b}" / f"{tag(series, x)}.json"
    if not f.exists():
        return None
    try:
        s = json.loads(f.read_text())["summary"]
    except Exception:
        return None
    return s["hit_rate"], s["retention_vs_backend"]


def bisect_points(vals_res):
    """vals_res: sorted [(x, (hit, ret))]; 3 interior points (geometric) between the largest x meeting the target and the next larger x
    that does not. 11-27 (--target other than 0.9): when every x meets the target, 2x and 4x the largest; when none does, 1/2 and 1/4
    of the smallest (the crossing lies outside the grid)"""
    known = [(x, r) for x, r in vals_res if r]
    ok = [x for x, r in known if r[1] >= TARGET]
    if known and not ok:
        lo_x = min(x for x, _ in known)
        return [round(lo_x / 2, 6), round(lo_x / 4, 6)] if lo_x > 1e-5 else []
    if not ok:
        return []
    lo = max(ok)
    bad = [x for x, r in known if x > lo and r[1] < TARGET]
    if not bad:
        return [round(lo * 2, 6), round(lo * 4, 6)] if lo < 50 else []
    hi = min(bad)
    return [round(lo * (hi / lo) ** (i / 4), 5) for i in (1, 2, 3)]


def series_list():
    return [("prox", PROX_GRID)] + [(f"init_at{at:g}", INIT_GRID) for at in ALPHA_T]


def tune(cells, workers, first_core):
    slots = list(range(first_core, first_core + workers))
    lock = threading.Lock()

    def do(job):
        with lock:
            c = slots.pop(0)
        try:
            run_one(*job, c)
        finally:
            with lock:
                slots.append(c)
                slots.sort()
    for rnd in range(ROUNDS):                  # round 0: the grids; then bisection (or extension past the grid's ends)
        jobs = []
        for cell in cells:
            prep, b = cell.split(":")
            for series, grid in series_list():
                if rnd == 0:
                    xs = grid
                else:
                    d = OUT / prep / f"trace_b{b}"
                    known = sorted(set(grid) | {float(f.stem.split("_")[-1]) for f in d.glob(f"{series}_*.json")})
                    xs = bisect_points([(x, result(prep, b, series, x)) for x in known])
                jobs += [(prep, b, series, x) for x in xs]
        print(f"round {rnd}: {len(jobs)} jobs", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(do, jobs))


def summary(cells):
    for cell in cells:
        prep, b = cell.split(":")
        best = {}
        for f in (OUT / prep / f"trace_b{b}").glob("*.json"):
            m = re.match(r"(prox|init_at[0-9.]+)_([0-9.e-]+)$", f.stem)
            if not m:
                continue
            r = result(prep, b, m.group(1), float(m.group(2)))
            if r and r[1] >= TARGET and r[0] > best.get(m.group(1), (0,))[0]:
                best[m.group(1)] = (r[0], r[1], float(m.group(2)))
        line = "; ".join(f"{k}: {100 * v[0]:.1f}% (ret {v[1]:.3f}, x={v[2]:g})" for k, v in sorted(best.items())) or "no setting reaches the target"
        print(f"{prep:18s} {b:7s} {line}")


def main():
    global TARGET, ROUNDS, NO_PIN, K, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--first-core", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--target", type=float, default=0.9, help="11-27: retention target of the bisection (T sweep); runs are stored "
                    "per setting, so every target shares them")
    ap.add_argument("--rounds", type=int, default=3, help="grid round + bisection / extension rounds")
    ap.add_argument("--no-pin", action="store_true", help="run unpinned at nice 19 (soaks up idle CPU between pinned jobs)")
    ap.add_argument("--k", type=int, default=10, help="11-27 vary k: answer size (results in aker_v2_k<k> unless k = 10)")
    a = ap.parse_args()
    K = a.k
    if K != 10:
        OUT = RES / f"aker_v2_k{K}"
    TARGET, ROUNDS = a.target, a.rounds
    NO_PIN = a.no_pin
    if a.summary:
        return summary(a.cells)
    tune(a.cells, a.workers, a.first_core)
    summary(a.cells)


if __name__ == "__main__":
    main()
