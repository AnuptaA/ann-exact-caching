"""Settings and helper commands shared by the baseline rounds (f07-aker, f07-qvcache, f08*-scale).

Open choices live here as named constants (a later decision is a one-line change): the label source, the selection floors, and
the tuning grids. Tuned settings are written to tuned_path(...) for the Phase 1 and Phase 5 rounds to read.

  python scripts/rounds/baseline_settings.py select-aker CELL BUDGET T K
  python scripts/rounds/baseline_settings.py timed-aker MODE CELL BUDGET T K OUT [STREAM]    MODE: aker | prox
  python scripts/rounds/baseline_settings.py qv-cell CELL BUDGET K
  python scripts/rounds/baseline_settings.py qv-untuned CELL BUDGET K
  python scripts/rounds/baseline_settings.py tuned-qv CELL BUDGET T K
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import common

# ---- open decisions ------------------------------------------------------------------------------------------------------
LABELS = "exact"        # tuning labels: "exact" (the prep's top-500, as jd) or "diskann" (the cell's DiskANN answers)
AKER_TOL = 0.01         # Aker and Proximity+ keep settings with retention >= T - AKER_TOL (0.89 at T = 0.9)
QV_TOL = 0.0            # QVCache keeps settings with retention >= T - QV_TOL (0.90); set to AKER_TOL for one floor
PROX_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]
INIT_GRID = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25]
ALPHA_T = [0.25, 0.1, 0.5]
QV_REGIONS = [(16, 8), (32, 16)]            # (PCA dimensions, buckets)
QV_D = [0.0, 0.05, 0.15, 0.3]
QV_MINI = [2, 4]
QV_P = 0.5
QV_P_EXTRA = [(0.0, 0.1), (0.0, 0.9), (0.15, 0.1), (0.15, 0.9)]      # (D, p) at 2 mini-indexes, regions 16 x 8
# ----------------------------------------------------------------------------------------------------------------------------

T0 = 0.9
AKER_ROUNDS, AKER_ROUNDS_OTHER_T = 3, 4
QV_PREFIX = 40000
TSWEEP_T = (0.8, 0.85, 0.95)
VARYK_K = (1, 5, 100)
TUNE_WORKERS = {"spacev": 8, "triviaqa": 8, "laion": 8, "medrag": 8, "scale": 8}
QV_TUNE_CPUSET = os.environ.get("RECAL_QV_TUNE_CPUSET", "8-31")
QV_TIMED_CPUSET = os.environ.get("RECAL_QV_TIMED_CPUSET", "4-7")
TP = Path(os.environ.get("TP", Path.home() / "third_party"))
QV_DIR = Path(os.environ.get("QV_DIR", TP / "qvcache-det"))
DRY_AKER = dict(prox=[0.02, 0.1], init=[0.01, 0.1], alpha_t=[0.25], rounds=2)

# Phase 8: SPACEV prefixes of the 10M base (the 10M point is the headline run), smallest first
SCALE_N = (1_000_000, 3_000_000, 30_000_000, 100_000_000)
SCALE_Z = ("0.6", "0.99")
SCALE_B = (0.01, 0.1)


def scale_cells():
    return [(f"spacev-aker-{z}-n{n}", b) for n in SCALE_N for z in SCALE_Z for b in SCALE_B]


def scale_split(cell):
    """('0.6', 1000000) of 'spacev-aker-0.6-n1000000'."""
    m = re.match(r"spacev-aker-([0-9.]+)-n(\d+)$", cell)
    return m.group(1), int(m.group(2))


# cells of Phase 1 with their budgets (decision budget first), T-sweep and vary-k cells (final_run_plan.md)
BUDGETS = {
    "spacev": [("spacev-aker-0.6", 0.01), ("spacev-aker-0.99", 0.01), ("spacev-aker-0.6", 0.1), ("spacev-aker-0.99", 0.1)],
    "triviaqa": [("triviaqa-ip-0.6", 0.01), ("triviaqa-ip-0.99", 0.01), ("triviaqa-ip-0.6", 0.1), ("triviaqa-ip-0.99", 0.1)],
    "laion": [("rc-diffusiondb", 0.01), ("rc-diffusiondb", 0.003), ("rc-diffusiondb", 0.03), ("rc-diffusiondb", 0.1)],
    "medrag": [("medrag-ip-100k", 0.001), ("medrag-ip-100k", 0.0003), ("medrag-ip-100k", 0.003)],
}
DECISION = {("spacev-aker-0.6", 0.01), ("spacev-aker-0.99", 0.01), ("triviaqa-ip-0.6", 0.01), ("triviaqa-ip-0.99", 0.01),
            ("rc-diffusiondb", 0.01), ("medrag-ip-100k", 0.001)}
VARYK_CELLS = {("spacev-aker-0.99", 0.01), ("triviaqa-ip-0.6", 0.01), ("medrag-ip-100k", 0.001)}
DRIFT = {"spacev-aker-0.6": "multishift", "triviaqa-ip-0.6": "shift", "rc-diffusiondb": "shift", "medrag-ip-100k": "shift"}


def dry_tag():
    return "_dry" if common.DRY else ""        # dry-run files never mix with the real ones


def aker_tune_dir(k=10):
    d = Path(common.RES) / "baselines" / f"aker_tune_{LABELS}{dry_tag()}"
    return d if k == 10 else d.with_name(f"{d.name}_k{k}")


def tuned_path(kind, cell, budget, T=T0, k=10):
    """Where the Phase 1 and Phase 5 rounds read a baseline's tuned setting (kind: aker | qvcache)."""
    return Path(common.RES) / "baselines" / f"tuned{dry_tag()}" / f"{kind}_{cell}_b{budget:g}_T{T:g}_k{k}.json"


def qv_res(k=10):
    base = ("qvcache_det" if LABELS == "exact" else f"qvcache_det_{LABELS}") + dry_tag()
    return base if k == 10 else f"{base}_k{k}"


def qv_prefix():
    """Stage-1 prefix of the QVCache tuning (a quarter of the dry stream)."""
    return common.DRY_QUERIES // 2 if common.DRY else QV_PREFIX


def qv_env(k=10, cpuset=None):
    env = f"QV_DIR={QV_DIR} QV_RES={qv_res(k)} QV_PCA_SAMPLE_RATE=10 QV_PREFIX_Q={qv_prefix()}"
    return env + (f" QV_CPUSET={cpuset}" if cpuset else "")


def qv_cell_dir(cell, budget, k=10):
    return Path(common.RES) / qv_res(k) / cell / f"b{budget:g}"


def merge_tuned(cell, budget, **parts):
    """The stationary (T 0.9, k 10) settings of every cell in one file for the Phase 1 and 5 rounds: RES/baselines/tuned_settings.json,
    keyed '<cell>|<budget>'. Dry runs do not touch it."""
    if common.DRY:
        return
    path = common.REPO / common.RES / "baselines" / "tuned_settings.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data.setdefault(f"{cell}|{budget:g}", {}).update(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)


def backend_file(cell):
    return f"{common.RES}/backends/{cell}/diskann.npz"


def qv_grid():
    g = [(D, m, QV_P, dims, bk) for (dims, bk) in QV_REGIONS for D in QV_D for m in QV_MINI]
    g += [(D, 2, p, 16, 8) for D, p in QV_P_EXTRA]
    return g


def aker_series(grids=None):
    return ["prox"] + [f"init_at{a:g}" for a in ALPHA_T]


def aker_tune_cmd(cell, budget, T=T0, k=10):
    """aker_tune.py for one cell and budget (settings are stored per run, so every T shares them)."""
    dry = common.DRY
    prox = DRY_AKER["prox"] if dry else PROX_GRID
    init = DRY_AKER["init"] if dry else INIT_GRID
    at = DRY_AKER["alpha_t"] if dry else ALPHA_T
    rounds = DRY_AKER["rounds"] if dry else (AKER_ROUNDS if abs(T - T0) < 1e-9 else AKER_ROUNDS_OTHER_T)
    fam = common.family(cell)
    env = f"RECAL_REPO={common.REPO} RECAL_PY={common.PY} AKER_TUNE_OUT={aker_tune_dir(10)} "
    if dry:
        env += f"AKER_MAX_REQUESTS={common.DRY_QUERIES} "
    cmd = (f"{env}{common.PY} simulations/approximate_hits/aker_real/aker_tune.py {cell}:{budget:g} --workers {TUNE_WORKERS.get(fam, 8)} "
           f"--no-pin --target {T:g} --rounds {rounds} --k {k} --prox-grid {' '.join(map(str, prox))} "
           f"--init-grid {' '.join(map(str, init))} --alpha-t {' '.join(map(str, at))}")
    if LABELS == "diskann":
        cmd += f" --backend-file {backend_file(cell)} --backend-target 0.95"
    return cmd


def select_aker(cell, budget, T=T0, k=10):
    """Per mode (Aker, Proximity+) the best hit rate among the tuning runs with retention >= T - AKER_TOL; none: highest retention."""
    d = common.REPO / aker_tune_dir(k) / cell / f"trace_b{budget:g}"
    cand = {"aker": [], "prox": []}
    for f in sorted(d.glob("*.json")):
        m = re.match(r"(prox|init_at[0-9.]+)_([0-9.e-]+)$", f.stem)
        if not m:
            continue
        try:
            s = json.loads(f.read_text())["summary"]
        except (KeyError, ValueError):
            continue
        cand["prox" if m.group(1) == "prox" else "aker"].append(
            dict(series=m.group(1), x=float(m.group(2)), hit=s["hit_rate"], ret=s["retention_vs_backend"]))
    out = dict(cell=cell, budget=budget, T=T, k=k, labels=LABELS, tol=AKER_TOL, runs={m: len(c) for m, c in cand.items()})
    for mode, cs in cand.items():
        ok = [c for c in cs if c["ret"] >= T - AKER_TOL]
        if cs:
            best = max(ok, key=lambda c: c["hit"]) if ok else max(cs, key=lambda c: c["ret"])
            out[mode] = dict(best, meets=bool(ok))
    if "aker" not in out or "prox" not in out:
        raise SystemExit(f"no tuning runs in {d}")
    path = common.REPO / tuned_path("aker", cell, budget, T, k)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    if abs(T - T0) < 1e-9 and k == 10:
        merge_tuned(cell, budget, aker=dict(series=out["aker"]["series"], frac=out["aker"]["x"]), prox=dict(frac=out["prox"]["x"]))
    print(json.dumps({m: out[m] for m in ("aker", "prox")}))
    return out


def timed_aker(mode, cell, budget, T, k, out, stream="trace"):
    """One timed run of Aker or Proximity+ at the tuned setting: the cache path timed, misses charged DiskANN's measured latency."""
    tuned = json.loads((common.REPO / tuned_path("aker", cell, budget, T, k)).read_text())[mode]
    sets = ["preset=final"] + common.base_sets(cell, budget, out, None, 1, seed=0)
    lat = f"{common.RES}/timing_v6/{cell}/backend_s50_lat.npy"
    shifted = f"{common.RES}/timing_v6/{cell}/backend_s50_{stream}_lat.npy"
    if stream != "trace" and (common.REPO / shifted).exists():
        lat = shifted
    sets += ["method=aker", "aker_real=True", "aker_real_delta=0", "mini_cache_share=0", "debt_budget=none", f"k={k}",
             f"timing_compose={lat}", f"stream={stream}"]
    if k == 100:           # DiskANN at its k = 100 search list: answers and latency
        sets += [f"backend_file={common.RES}/backends/{cell}-k100/diskann.npz",
                 f"timing_compose={common.RES}/timing_v6/{cell}-k100/backend_s50_lat.npy"]
    tp = os.environ.get("TP", str(TP))
    boost = f"{tp}/boost-install/lib:{tp}/faiss-install/lib64"
    if mode == "prox":
        sets += [f"aker_real_prox={tuned['x']}"]
        env = f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={tp}/aker_prox/build/lib:{boost}"
    else:
        sets += ["aker_real_prox=none", f"aker_real_at={tuned['series'].split('at')[1]}", "aker_real_al=1.1"]
        env = (f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={tp}/aker_init/build/lib:{boost} AKER_SHIM=libakershim_init.so "
               f"AKER_INIT_FRAC={tuned['x']}")
    cmd = common.run_command(sets).replace("PYTHONPATH=. ", f"PYTHONPATH=. {env} ", 1)
    Path(out).mkdir(parents=True, exist_ok=True)
    print(cmd, flush=True)
    return subprocess.run(cmd, shell=True, cwd=common.REPO).returncode


def qv_cell(cell, budget, k=10):
    """cell.json of qv_real.py under results/<qv_res>/<cell>/b<budget>: stream, labels, budget in vectors; dry: a short stream."""
    import numpy as np
    sys.path.insert(0, str(common.REPO))
    from simulations.approximate_hits.run_e2e_oracle_trace import AKER, WORKLOADS

    res = Path(common.RES)
    prep = res / "online" / cell
    meta = json.loads((prep / "meta.json").read_text())
    p = AKER / WORKLOADS[meta["trace"]]["base"]
    db = p.with_name(p.stem + "-f32.npy")
    out = qv_cell_dir(cell, budget, k)
    out.mkdir(parents=True, exist_ok=True)
    if LABELS == "diskann":
        np.save(out / "top.npy", np.load(backend_file(cell))["answer_0.95"])
        top = out / "top.npy"
    else:
        top = prep / "top500.npy" if (prep / "top500.npy").exists() else prep / "top128.npy"
    stream = np.load(prep / "streams.npz")["trace"]
    if common.DRY:
        stream = stream[:common.DRY_QUERIES]
    np.save(out / "stream.npy", stream)
    if meta.get("base_file"):          # scaling past 10M: a longer float32 base of the same data
        db = Path(meta["base_file"])
    n_db = int(meta.get("n_db_prefix") or np.load(db, mmap_mode="r").shape[0])
    rel = lambda path: f"/ann/{os.path.relpath(path, common.REPO)}" if Path(path).is_absolute() else f"/ann/{path}"
    cell_json = dict(workload=cell, budget_frac=budget, db=rel(db), q=rel(prep / "q.npy"), top=rel(top), stream="/out/stream.npy",
                     warmup=min(20000, len(stream) // 5), budget=int(round(budget * n_db)), k=k, n_db=n_db)
    (out / "cell.json").write_text(json.dumps(cell_json, indent=1))
    print(cell, budget, cell_json["budget"], "vectors,", len(stream), "requests, warm-up", cell_json["warmup"])


def qv_untuned(cell, budget, k=10):
    os.environ.update(QV_DIR=str(QV_DIR), QV_RES=qv_res(k), QV_PCA_SAMPLE_RATE="10", QV_CPUSET=QV_TUNE_CPUSET)
    sys.path.insert(0, str(common.REPO / "simulations" / "approximate_hits"))
    import qv_untuned

    if common.DRY:
        qv_untuned.D_MAX, qv_untuned.PREFIX = 0.05, qv_prefix()
    qv_untuned.cell(cell, f"{budget:g}")


def tuned_qv(cell, budget, T=T0, k=10):
    d = common.REPO / qv_cell_dir(cell, budget, k)
    name = "final.json" if abs(T - T0) < 1e-9 else f"final_T{T:g}.json"
    fin = json.loads((d / name).read_text())
    run = json.loads((d / "runs" / f"full_{fin['setting']}.json").read_text())
    a = run["args"]
    out = dict(cell=cell, budget=budget, T=T, k=k, labels=LABELS, tol=QV_TOL, setting=fin["setting"], hit=fin["hit_mean"],
               ret=fin["retention_mean"], meets=fin["meets_target_fresh"],
               args={x: a[x] for x in ("D", "mini", "p", "pca_dim", "buckets", "memory_L", "strategy") if x in a})
    path = common.REPO / tuned_path("qvcache", cell, budget, T, k)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    if abs(T - T0) < 1e-9 and k == 10:
        merge_tuned(cell, budget, qvcache=out["args"])
    print(json.dumps(out))


def main(argv):
    cmd, a = argv[0], argv[1:]
    if cmd == "select-aker":
        select_aker(a[0], float(a[1]), float(a[2]), int(a[3]))
    elif cmd == "timed-aker":
        return timed_aker(a[0], a[1], float(a[2]), float(a[3]), int(a[4]), a[5], a[6] if len(a) > 6 else "trace")
    elif cmd == "qv-cell":
        qv_cell(a[0], float(a[1]), int(a[2]))
    elif cmd == "qv-untuned":
        qv_untuned(a[0], float(a[1]), int(a[2]))
    elif cmd == "tuned-qv":
        tuned_qv(a[0], float(a[1]), float(a[2]), int(a[3]))
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
