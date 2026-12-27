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
Staged (AKER_PREFIX_REQ > 0, as the reference QVCache tuning): the grids, bisection and the stage-2 variants (alpha_L, filter ef) run on
a prefix of the stream (results in trace_b<b>_pre); the 3 best settings per mode (by prefix hit rate at retention >= target,
none: the 2 highest retention) then run on the full stream (trace_b<b>).

  python3 simulations/approximate_hits/aker_real/aker_tune.py spacev-aker-0.6:0.01 ... [--workers 8] [--first-core 0]
  python3 simulations/approximate_hits/aker_real/aker_tune.py --summary CELL ...
  11-27, sweep of the target T: --target 0.8 --rounds 4 [--no-pin] (same result folder; the runs are per setting)
"""
import os
import json
import argparse
import threading
import shutil
import sys
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).parent))
import aker_series  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent))
import aker_bytes  # noqa: E402

REPO = Path(os.environ.get("RECAL_REPO", Path(__file__).resolve().parents[3]))
RES = REPO / "simulations/approximate_hits/results"
OUT = Path(os.environ["AKER_TUNE_OUT"]) if os.environ.get("AKER_TUNE_OUT") else RES / "aker_v2"
PY = os.environ.get("RECAL_PY", ".venv-ann/bin/python")
TP = Path(os.environ.get("TP", Path.home() / "third_party"))
B = f"{TP}/boost-install/lib:{TP}/faiss-install/lib64"
MAXREQ = int(os.environ.get("AKER_MAX_REQUESTS", 0))      # dry runs: a short stream
PREFIX_REQ = int(os.environ.get("AKER_PREFIX_REQ", 0))    # stage-1 prefix (0: no stages, every run on the full stream)
POOL_FRAC = os.environ.get("AKER_POOL_FRAC")             # pool slots as a share of the database (byte budget), '' / unset: --budget
DIRSUF = ""                                               # "_pre" while a stage runs on the prefix
TOP = 3
ALPHA_L_EXTRA = [1.0, 1.25]
FILTER_EF_EXTRA = [(16, 8), (32, 16), (64, 32)]            # (efSearch, efConstruction); the library's 8 / 16 is the default
BACKEND = []          # --backend-file / --backend-target of eval_aker_real.py (labels = the backend's answers instead of the exact top-500)
TARGET = 0.9
ROUNDS = 3
CHARGE = None  # (limit, d, coord, budget_bytes): a pass also needs its charge share at most limit
NO_PIN = False
K = 10
PROX_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]
INIT_GRID = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25]
ALPHA_T = [0.25, 0.1, 0.5, 0.75, 0.9]


def tag(series, x):
    return f"{series}_{x:g}"


def cell_dir(prep, b):
    return OUT / prep / f"trace_b{b}{DIRSUF}"


def run_one(prep, b, series, x, core):
    """series: 'prox' or 'init_at<alpha_T>', with the optional variant suffixes of aker_series."""
    out = cell_dir(prep, b)
    t = tag(series, x)
    f = out / f"{t}.json"
    if f.exists():
        return
    (out / "logs").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(REPO))
    common = [PY, "-u", "simulations/approximate_hits/aker_real/eval_aker_real.py", "--prep",
              f"simulations/approximate_hits/results/online/{prep}", "--budget", str(b), "--delta", "0", "--stream", "trace", "--out", str(f),
              "--k", str(K)] + BACKEND
    if POOL_FRAC:
        common += ["--pool-frac", POOL_FRAC]
    nreq = PREFIX_REQ if DIRSUF else MAXREQ
    if nreq:
        common += ["--max-requests", str(nreq), "--warmup", str(nreq // 5)]
    sp = aker_series.parse(series)
    env.update(aker_series.env(series))
    if sp["mode"] == "prox":
        env["LD_LIBRARY_PATH"] = f"{TP}/aker_prox/build/lib:{B}"
        cmd = common + ["--prox-frac", str(x)]
    else:
        env["LD_LIBRARY_PATH"] = f"{TP}/aker_init/build/lib:{B}"
        env["AKER_SHIM"] = "libakershim_init.so"
        env["AKER_INIT_FRAC"] = str(x)
        cmd = common + ["--alpha-tighten", str(sp["at"]), "--alpha-loosen", str(sp["al"])]
    pin = [] if NO_PIN else ["taskset", "-c", str(core)] if shutil.which("taskset") else ["nice", "-n", "19"]
    cmd = (["nice", "-n", "19"] if NO_PIN else pin) + cmd
    with open(out / "logs" / f"{t}.txt", "w") as lf:
        subprocess.run(cmd, cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT)


def result(prep, b, series, x):
    f = cell_dir(prep, b) / f"{tag(series, x)}.json"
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


def stage_runs(prep, b):
    """[(series, x, hit, retention)] of every finished run in the current stage folder."""
    out = []
    for f in sorted(cell_dir(prep, b).glob("*.json")):
        sx = aker_series.split(f.stem)
        r = result(prep, b, *sx) if sx else None
        if r:
            out.append((sx[0], sx[1], r[0], r[1]))
    return out


def best_per_mode(runs, n=TOP):
    """The n best (series, x) per mode by hit rate at retention >= TARGET; none: the 2 with the highest retention."""
    out = []
    for mode in ("prox", "aker"):
        rs = [r for r in runs if aker_series.parse(r[0])["mode"] == mode]
        ok = sorted((r for r in rs if r[3] >= TARGET), key=lambda r: -r[2])[:n]
        out += [(r[0], r[1]) for r in (ok or sorted(rs, key=lambda r: -r[3])[:2])]
    return out


def variant_jobs(prep, b):
    """Stage 2: alpha_L and filter-ef variants of the best settings (alpha_L only for Aker's own adaptive rule)."""
    jobs = []
    for series, x in best_per_mode(stage_runs(prep, b)):
        sp = aker_series.parse(series)
        base = f"init_at{sp['at']:g}" if sp["mode"] == "aker" else "prox"
        if sp["mode"] == "aker":
            jobs += [(prep, b, aker_series.make(base, al=al), x) for al in ALPHA_L_EXTRA]
        jobs += [(prep, b, aker_series.make(base, al=sp["al"], fs=fs, fc=fc), x) for fs, fc in FILTER_EF_EXTRA]
    return jobs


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
    global DIRSUF
    DIRSUF = "_pre" if PREFIX_REQ else ""
    for rnd in range(ROUNDS):                  # round 0: the grids; then bisection (or extension past the grid's ends)
        jobs = []
        for cell in cells:
            prep, b = cell.split(":")
            for series, grid in series_list():
                if rnd == 0:
                    xs = grid
                else:
                    d = cell_dir(prep, b)
                    known = sorted(set(grid) | {float(f.stem.split("_")[-1]) for f in d.glob(f"{series}_*.json")
                                                if aker_series.split(f.stem) == (series, float(f.stem.split("_")[-1]))})
                    xs = bisect_points([(x, result(prep, b, series, x)) for x in known])
                jobs += [(prep, b, series, x) for x in xs]
        print(f"round {rnd}: {len(jobs)} jobs", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(do, jobs))
    if not PREFIX_REQ:
        return
    jobs = [j for cell in cells for j in variant_jobs(*cell.split(":"))]
    print(f"variants: {len(jobs)} jobs", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(do, jobs))
    full = []
    for cell in cells:
        prep, b = cell.split(":")
        full += [(prep, b, series, x) for series, x in best_per_mode(stage_runs(prep, b))]
    DIRSUF = ""
    print(f"full stream: {len(full)} jobs", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(do, full))


def run_jobs(jobs, workers, first_core):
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
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(do, jobs))


def ranked_aker(prep, b, mode="aker"):
    """Settings of one mode (aker or prox) of the prefix stage that meet the target, best prefix hit rate first (the order
    best_per_mode takes its top 3)."""
    global DIRSUF
    DIRSUF = "_pre"
    runs = [r for r in stage_runs(prep, b) if aker_series.parse(r[0])["mode"] == mode and r[3] >= TARGET]
    DIRSUF = ""
    return [(r[0], r[1]) for r in sorted(runs, key=lambda r: -r[2])]


def charge_share(prep, b, series, x):
    """Logical bytes of the finished run's cache (its final status) over the budget."""
    _, d, coord, budget_bytes = CHARGE
    status = json.loads((cell_dir(prep, b) / f"{tag(series, x)}.json").read_text())["status"]
    used = aker_bytes.bytes_of(aker_bytes.parse_status(status), d, coord, K, aker_series.parse(series)["mode"] == "aker")
    return used / budget_bytes


def passes(prep, b, series, x, retention):
    return retention >= TARGET and (CHARGE is None or charge_share(prep, b, series, x) <= CHARGE[0])


def confirm_until_floor(cells, workers, first_core, max_new=None, mode="aker", max_batches=None):
    """Full-stream runs of the ranked Aker settings in rank order, a batch of `workers` at a time, until a batch holds a run with
    retention >= TARGET (and the charge limit, when set) or the list ends. Runs that already exist count as tried. max_new caps the
    new runs (dry runs); max_batches the batches that start a new run."""
    global DIRSUF
    DIRSUF = ""
    for cell in cells:
        prep, b = cell.split(":")
        ranked = ranked_aker(prep, b, mode)
        tried, new, new_batches = [], 0, 0
        for i in range(0, len(ranked), workers):
            batch = ranked[i:i + workers]
            todo = [(prep, b, s, x) for s, x in batch if result(prep, b, s, x) is None]
            if todo and max_batches is not None:
                if new_batches >= max_batches:
                    break
                new_batches += 1
            if max_new is not None:
                todo = todo[:max(0, max_new - new)]
            print(f"confirm batch {i // workers}: {len(todo)} new runs", flush=True)
            run_jobs(todo, workers, first_core)
            new += len(todo)
            for rank, (s, x) in enumerate(batch, start=i):
                r = result(prep, b, s, x)
                if r:
                    tried.append(dict(rank=rank, series=s, x=x, hit=r[0], ret=r[1], meets=passes(prep, b, s, x, r[1]),
                                      **(dict(charge=charge_share(prep, b, s, x)) if CHARGE else {})))
            if any(t["meets"] for t in tried) or (max_new is not None and new >= max_new):
                break
        out = dict(target=TARGET, ranked=len(ranked), tried=len(tried), new_runs=new, passed=any(t["meets"] for t in tried),
                   remaining=len(ranked) - len(tried), runs=tried)
        (cell_dir(prep, b) / ("CONFIRM.json" if mode == "aker" else f"CONFIRM_{mode}.json")).write_text(json.dumps(out, indent=1))
        print(json.dumps({k: v for k, v in out.items() if k != "runs"}), flush=True)


def summary(cells):
    for cell in cells:
        prep, b = cell.split(":")
        best = {}
        for f in cell_dir(prep, b).glob("*.json"):
            sx = aker_series.split(f.stem)
            if not sx:
                continue
            r = result(prep, b, *sx)
            if r and r[1] >= TARGET and r[0] > best.get(sx[0], (0,))[0]:
                best[sx[0]] = (r[0], r[1], sx[1])
        line = "; ".join(f"{k}: {100 * v[0]:.1f}% (ret {v[1]:.3f}, x={v[2]:g})" for k, v in sorted(best.items())) or "no setting reaches the target"
        print(f"{prep:18s} {b:7s} {line}")


def main():
    global TARGET, ROUNDS, NO_PIN, K, OUT, PROX_GRID, INIT_GRID, ALPHA_T, BACKEND, CHARGE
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
    ap.add_argument("--prox-grid", type=float, nargs="+", default=None, help="Proximity+ grid (default PROX_GRID)")
    ap.add_argument("--init-grid", type=float, nargs="+", default=None, help="Aker initial-threshold grid (default INIT_GRID)")
    ap.add_argument("--alpha-t", type=float, nargs="+", default=None, help="Aker alpha_T values (default ALPHA_T)")
    ap.add_argument("--confirm-until-floor", action="store_true", help="only the full-stream confirmation of Aker's ranked prefix "
                    "settings, in rank order, until one meets --target or the list ends (CONFIRM.json in the cell folder)")
    ap.add_argument("--confirm-mode", choices=["aker", "prox"], default="aker", help="with --confirm-until-floor: which mode's ranked list")
    ap.add_argument("--max-batches", type=int, default=None, help="with --confirm-until-floor: at most this many batches with a new run")
    ap.add_argument("--charge-limit", type=float, default=None, help="with --confirm-until-floor: a pass also needs a charge share "
                    "of the budget at most this; needs --geometry")
    ap.add_argument("--geometry", default=None, help="d,coord_bytes,budget_bytes of the cell, for --charge-limit")
    ap.add_argument("--max-new", type=int, default=None, help="with --confirm-until-floor: at most this many new runs (dry runs)")
    ap.add_argument("--backend-file", default=None, help="labels = this backend's answers (needs --backend-target)")
    ap.add_argument("--backend-target", default="0.95")
    a = ap.parse_args()
    K = a.k
    if K != 10:
        OUT = OUT.with_name(f"{OUT.name}_k{K}")
    PROX_GRID = a.prox_grid or PROX_GRID
    INIT_GRID = a.init_grid or INIT_GRID
    ALPHA_T = a.alpha_t or ALPHA_T
    if a.backend_file:
        BACKEND = ["--backend-file", a.backend_file, "--backend-target", a.backend_target]
    TARGET, ROUNDS = a.target, a.rounds
    if a.charge_limit is not None:
        if not a.geometry:
            ap.error("--charge-limit needs --geometry")
        d, coord, budget_bytes = a.geometry.split(",")
        CHARGE = (a.charge_limit, int(d), int(coord), float(budget_bytes))
    NO_PIN = a.no_pin
    if a.summary:
        return summary(a.cells)
    if a.confirm_until_floor:
        confirm_until_floor(a.cells, a.workers, a.first_core, a.max_new, a.confirm_mode, a.max_batches)
        return summary(a.cells)
    tune(a.cells, a.workers, a.first_core)
    summary(a.cells)


if __name__ == "__main__":
    main()
