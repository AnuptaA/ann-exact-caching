"""p13-lance: LanceDB as the second backend, simulated at R = 100 with K'max 50 on all six cells: PQ shells (a global PQ with
LanceDB's IVF_PQ settings and size; the real codes are residual to the IVF centroids, a documented caveat), LanceDB's answers as
labels, full streams, one seed, at 1% and 10% (MedRAG 0.1% and 0.3%). The PQ folder is built first (lance_pq.py, idempotent: kept when present). Post: a timed seed-0
run per cell for the cache path, and the modeled report (lance_report.py): hit rate, modeled speedup with the miss-fetch rule
(sync where the deep query costs no more than the normal one, else background), the synchronous speedup (the dotted line) and the
S3 reads per query for both."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p13-lance"
R = 100
MAX_BALL_K = 50
SEEDS = (0,)
# decision budget -> the two budgets run (1% and 10%; MedRAG 0.1% and 0.3%)
BUDGETS = {0.01: (0.01, 0.1), 0.001: (0.001, 0.003)}
LAT_EVERY = 50     # both latency files time every 50th request (lance_backend.py, lance_depth_latency.py default)
PQ = ["core_shell_code=pq", "f=0.99"]


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _module("r04-deeplist")
TUNE = _module("r01a-tune")


def cells(dataset):
    return [(cell, b) for cell, decision in DEEP.cells(dataset) for b in BUDGETS[decision]]


def tag(dataset, cell, budget):
    """"" at the decision budget (the names of the single-budget layout), "_b<budget>" at the other."""
    return "" if budget == dict(DEEP.cells(dataset))[cell] else f"_b{budget:g}"


def pq_dir(cell):
    return f"{common.RES}/backends/{common.family(cell)}-lancepq"


def ensure_pq(cell):
    """Builds the LanceDB-settings PQ of the cell's dataset family when its folder is missing."""
    out = pq_dir(cell)
    if (common.REPO / out / "ann_pq_compressed.bin").exists():
        return
    cmd = f"{common.PY} simulations/approximate_hits/lance_pq.py --cell {cell} --out {out} --res {common.RES}"
    print(f"building the LanceDB PQ for {cell}: {cmd}", flush=True)
    subprocess.run(cmd, shell=True, cwd=common.REPO, check=True, env=dict(os.environ, PYTHONPATH=str(common.REPO)))


def lance_sets(sets, cell):
    out = [s for s in sets if not s.startswith("backend_file=")]
    return out + [f"backend_file={common.RES}/backends/{cell}-lance/lance.npz"]


def lance_run_sets(dataset, cell, budget, name, threads, seed):
    sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                            variant=DEEP.variant(dataset))
    return lance_sets(sets, cell) + [f"R={R}", f"max_ball_k={MAX_BALL_K}", f"core_pq_dir={pq_dir(cell)}"] + PQ


def jobs(dataset, cell, budget, threads):
    ensure_pq(cell)
    out = []
    for seed in SEEDS:
        name = f"{cell}{tag(dataset, cell, budget)}_R{R}_lancepq_s{seed}"
        out.append((name, ["preset=final"] + lance_run_sets(dataset, cell, budget, name, threads, seed)))
    return out


LAT_FILES = ("timing_v6/{cell}-lance/backend_s50_lat.npy", "backend_timing/{cell}-lance/lat_normal.npy")


def lat_file(cell):
    """LanceDB's normal-query latencies: the first location that exists (SPACEV keeps them with its depth curve)."""
    paths = [f"{common.RES}/{p.format(cell=cell)}" for p in LAT_FILES]
    return next((p for p in paths if (common.REPO / p).exists()), paths[0])


def post(dataset, cell, budget, threads):
    steps = []
    if not (common.REPO / lat_file(cell)).exists():
        raise SystemExit(f"no LanceDB latency file for {cell}: {lat_file(cell)}")
    common.require_own_latency(lat_file(cell))
    suffix = tag(dataset, cell, budget)
    name = f"{cell}{suffix}_R{R}_lancepq_timed_s0"
    sets = lance_run_sets(dataset, cell, budget, name, threads, 0) + [f"timing_compose={lat_file(cell)}", "timing_every=1", f"timing_compose_every={LAT_EVERY}", "log_served=True"]
    run_dir = common.RUNS / RUN / dataset / name
    steps.append((name, common.run_command(["preset=final"] + sets), str(run_dir / "ogreedy.json"), []))
    report = common.RUNS / RUN / dataset / f"{cell}{suffix}_report"
    cmd = (f"{common.PY} simulations/approximate_hits/lance_report.py --cell {cell} --res {common.RES} "
           f"--runs {common.RUNS / RUN / dataset} --out {report / 'report.json'}" + (f" --tag {suffix}" if suffix else ""))
    steps.append((f"{cell}{suffix}_report", cmd, str(report / "report.json"), []))
    return steps


def expected(dataset, cell, budget):
    """Files (relative to RUNS/p13-lance/<dataset>) of a complete cell."""
    files = []
    suffix = tag(dataset, cell, budget)
    for run in [f"{cell}{suffix}_R{R}_lancepq_s{seed}" for seed in SEEDS] + [f"{cell}{suffix}_R{R}_lancepq_timed_s0"]:
        files += [f"{run}/ogreedy.json", f"{run}/DONE"]
    return files + [f"{cell}{suffix}_report/report.json", f"{cell}{suffix}_report/DONE"]
