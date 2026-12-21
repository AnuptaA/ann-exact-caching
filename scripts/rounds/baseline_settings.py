"""Settings and helper commands shared by the baseline rounds (f07-aker, f07-qvcache, f08*-scale).

Decisions live here as named constants: the label source (DiskANN's answers, the headline's labels), one selection floor
(T - 0.01) for every baseline, the tuning grids, and the byte basis. Every baseline is sized from the same byte budget M as ReCal
(budget x N x d x native bytes per coordinate); Aker's pool slots and QVCache's points are derived from M with the byte models
below. Tuned settings are written to tuned_path(...) for the Phase 1 and Phase 5 rounds to read.

  python scripts/rounds/baseline_settings.py select-aker CELL BUDGET T K
  python scripts/rounds/baseline_settings.py timed-aker MODE CELL BUDGET T K OUT [STREAM]    MODE: aker | prox
  python scripts/rounds/baseline_settings.py qv-cell CELL BUDGET K
  python scripts/rounds/baseline_settings.py qv-untuned CELL BUDGET K
  python scripts/rounds/baseline_settings.py tuned-qv CELL BUDGET T K
  python scripts/rounds/baseline_settings.py pool-frac CELL BUDGET K          Aker pool slots / N under the byte budget
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import common

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simulations" / "approximate_hits" / "aker_real"))
import aker_series  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simulations" / "approximate_hits"))
import qv_bytes  # noqa: E402
from qv_bytes import (QV_REGION_BASE_BYTES, QV_REGIONS_ALLOWANCE, QV_N_MINI, QV_ROW_HEADER_BYTES,  # noqa: E402,F401
                      QV_STATE_COORD_BYTES, QV_TAG_MAP_BYTES)

# ---- decisions (final_run_plan.md item on the baseline grids) -------------------------------------------------------------
LABELS = "diskann"      # tuning labels: the cell's DiskANN answers (backend_target 0.95), as the headline's
AKER_TOL = 0.01         # one selection floor for all baselines: retention >= T - 0.01 (0.89 at T = 0.9)
QV_TOL = 0.01
PROX_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]
INIT_GRID = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25]
ALPHA_T = [0.25, 0.1, 0.5, 0.75, 0.9]       # the paper's 0.25 and the repo config's 0.9 included
AKER_PREFIX = 40000                         # stage-1 prefix of the Aker tuning (as QVCache's)
QV_REGIONS = [(16, 8), (32, 16)]            # (PCA dimensions, buckets)
QV_D = [0.0, 0.05, 0.15, 0.3]
QV_MINI = [2, 4]
QV_P = [0.5, 0.9]                           # 0.9 is the paper's alpha
QV_P_EXTRA = [(0.0, 0.1), (0.15, 0.1)]      # (D, p) at 2 mini-indexes, regions 16 x 8
QV_PCA_RATES = [100, 1]                     # PCA sample checks at the final setting (1 in 100 and all of the 100K-vector file)
# Byte models, the same rule for every system (ReCal's recal accounting included): every stored vector is charged at the data's
# native precision (coord bytes per coordinate: int8 on SPACEV, float32 elsewhere), whatever the implementation stores; all other
# structures are charged at their logical bytes (links, ids, id maps, slots, metadata; no mutexes, allocator headers or growth
# capacity). Sources: vendored Aker (third_party/aker) and the QVCache artifact at 39731c6 (with DiskANN's in-memory index).
# Aker (the shim stores float32, so its real memory is larger on SPACEV; not charged):
#   pooled object: VectorSlot 56 (vptr, header 16, data ptr, 2 aux, state, distance) + pool map node 32 + coord d vector
#   entry: ANNSCacheEntry 80 + neighbors_list 8 k + lookup-table node 32 + query VectorSlot 56 + coord d query vector
#          + filter: coord d vector, faiss HNSW (levels 4, offsets 8, links 4 (2 M + M / (M - 1))), IDMap id 8, reg_map node 32
AKER_SLOT_BYTES, AKER_MAP_NODE_BYTES, AKER_ENTRY_BYTES, AKER_NEIGHBOR_PTR_BYTES = 56, 32, 80, 8
AKER_FILTER_M, AKER_FILTER_IDMAP_BYTES = 4, 8
# pooled objects per entry in the pool at capacity: m01 saw 8.65 (SPACEV 0.6) and 5.28 (LAION); 5 never under-charges those cells
AKER_OBJECTS_PER_ENTRY = 5.0
# QVCache (the python binding is float only, charged at native precision; create_memory_index passes aligned_dim as the graph
# degree R, not the R argument):
#   per point: coord d vector, 4 a graph row (a = d rounded up to 8, max degree a) + 24 row header, tag maps 12
#   fixed: PCA components, mean, min and max (float32, (d P + d + 2 P) 4) and one record per visited region (theta map node, key,
#   4 thetas, insertion-order node: 272 + 2 P bytes; formulas in simulations/approximate_hits/qv_bytes.py). The region count depends
#   on the stream and the (P, buckets) grid (MedRAG 0.1%: 19,877 regions at 16 x 8 and 59,218 at 32 x 16 after 40,000 requests), so:
#   the prefix stage runs at the cell capacity (QV_REGIONS_ALLOWANCE records) and records the count (qv_real.py, pca_regions); the
#   full-stream stage (qv_det_final.py) re-sizes each configuration at its own prefix count and re-runs it once at the full-stream
#   count if that exceeds the charge; final.json reports regions charged and measured.
# Robustness line: every baseline also runs at its pre-audit budget (nominal constants of the first sizing: Aker object 48 + c d, entry
# 80 + c d + 32 shared by k objects; QVCache c d + 260 per point, 512 regions of 16 bytes) on these cells, at the audited run's tuned
# settings, full stream, seed 0
OLD_AKER_OBJECT, OLD_AKER_ENTRY, OLD_AKER_FILTER = 48, 80, 32
OLD_QV_TAG, OLD_QV_GRAPH_R, OLD_QV_REGION = 4, 64, 16
ROBUST = {("spacev-aker-0.6", 0.01), ("rc-diffusiondb", 0.01)}
# ----------------------------------------------------------------------------------------------------------------------------

T0 = 0.9
AKER_ROUNDS, AKER_ROUNDS_OTHER_T = 3, 4
QV_PREFIX = 40000
E00_RES = "qvcache_det_diskann_e00"        # round e00-qvregions (region-count experiment)
TSWEEP_T = (0.8, 0.85, 0.95)
VARYK_K = (1, 5, 100)
TUNE_WORKERS = {"spacev": 8, "triviaqa": 8, "laion": 8, "medrag": 8, "scale": 8}
QV_TUNE_CPUSET = os.environ.get("RECAL_QV_TUNE_CPUSET", "8-31")
QV_TIMED_CPUSET = os.environ.get("RECAL_QV_TIMED_CPUSET", common.block_spec("qvcache"))
TP = Path(os.environ.get("TP", Path.home() / "third_party"))
QV_DIR = Path(os.environ.get("QV_DIR", TP / "qvcache-det"))
DRY_AKER = dict(prox=[0.02, 0.1], init=[0.01, 0.1], alpha_t=[0.25], rounds=2)
AKER_PREFIX_DRY = 15000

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
    return common.dry_tag()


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
    g = [(D, m, p, dims, bk) for (dims, bk) in QV_REGIONS for D in QV_D for m in QV_MINI for p in QV_P]
    g += [(D, 2, p, 16, 8) for D, p in QV_P_EXTRA]
    return g


def aker_tune_cmd(cell, budget, T=T0, k=10):
    """aker_tune.py for one cell and budget (settings are stored per run, so every T shares them). Bisection aims at the
    selection floor T - AKER_TOL; the pool slots come from the byte budget (pool-frac)."""
    dry = common.DRY
    prox = DRY_AKER["prox"] if dry else PROX_GRID
    init = DRY_AKER["init"] if dry else INIT_GRID
    at = DRY_AKER["alpha_t"] if dry else ALPHA_T
    rounds = DRY_AKER["rounds"] if dry else (AKER_ROUNDS if abs(T - T0) < 1e-9 else AKER_ROUNDS_OTHER_T)
    fam = common.family(cell)
    env = (f"RECAL_REPO={common.REPO} RECAL_PY={common.PY} AKER_TUNE_OUT={aker_tune_dir(10)} "
           f"AKER_PREFIX_REQ={AKER_PREFIX_DRY if dry else AKER_PREFIX} ")
    if dry:
        env += f"AKER_MAX_REQUESTS={common.DRY_QUERIES} "
    pool = f"{aker_tune_dir(k)}/{cell}/trace_b{budget:g}/POOL_FRAC"
    cmd = (f"export AKER_POOL_FRAC=$({common.PY} scripts/rounds/baseline_settings.py pool-frac {cell} {budget:g} {k}) && "
           f"test -n \"$AKER_POOL_FRAC\" && mkdir -p $(dirname {pool}) && echo $AKER_POOL_FRAC > {pool} && "
           f"{env}{common.PY} simulations/approximate_hits/aker_real/aker_tune.py {cell}:{budget:g} --workers {TUNE_WORKERS.get(fam, 8)} "
           f"--no-pin --target {T - AKER_TOL:g} --rounds {rounds} --k {k} --prox-grid {' '.join(map(str, prox))} "
           f"--init-grid {' '.join(map(str, init))} --alpha-t {' '.join(map(str, at))}")
    if LABELS == "diskann":
        cmd += f" --backend-file {backend_file(cell)} --backend-target 0.95"
    return cmd


def cell_geometry(cell):
    """(n_db, d, bytes per coordinate) of a cell's base: what the byte budget M = budget x n_db x d x coord is made of."""
    import numpy as np
    sys.path.insert(0, str(common.REPO))
    from simulations.approximate_hits.run_e2e_oracle_trace import AKER, WORKLOADS

    prep = Path(common.RES) / "online" / cell
    meta = json.loads((prep / "meta.json").read_text())
    p = AKER / WORKLOADS[meta["trace"]]["base"]
    db = Path(meta["base_file"]) if meta.get("base_file") else p.with_name(p.stem + "-f32.npy")
    n_db = int(meta.get("n_db_prefix") or np.load(db, mmap_mode="r").shape[0])
    d = int(np.load(prep / "q.npy", mmap_mode="r").shape[1])
    return n_db, d, 1 if cell.startswith("spacev") else 4


def faiss_hnsw_bytes(m):
    """Bytes per element of a faiss HNSW graph without the vector: levels, offsets, level-0 links (2 m) and the upper levels
    (a node reaches level l with probability m^-l, m links each)."""
    return 4 + 8 + 4 * (2 * m + m / (m - 1))


def aker_object_bytes(d, coord):
    """One pooled neighbor: slot, pool map node and the vector at native precision."""
    return AKER_SLOT_BYTES + AKER_MAP_NODE_BYTES + coord * d


def aker_entry_bytes(d, coord, k=10):
    """One cache entry: entry struct, neighbor pointer list, lookup node, query slot and vector, and its share of the filter."""
    filt = coord * d + faiss_hnsw_bytes(AKER_FILTER_M) + AKER_FILTER_IDMAP_BYTES + AKER_MAP_NODE_BYTES
    return (AKER_ENTRY_BYTES + AKER_NEIGHBOR_PTR_BYTES * k + AKER_MAP_NODE_BYTES + AKER_SLOT_BYTES
            + coord * d + filt)


def aker_pool_slots(budget, n_db, d, coord, k=10):
    """Pool slots of Aker (and Proximity+) whose full cache, entries and filter included, costs M (coord: bytes of the native
    coordinate that M is made of)."""
    per_slot = aker_object_bytes(d, coord) + aker_entry_bytes(d, coord, k) / AKER_OBJECTS_PER_ENTRY
    return max(1, int(budget * n_db * d * coord / per_slot))


def qv_point_bytes(d, coord):
    return qv_bytes.point_bytes(d, coord)


def qv_region_bytes(dims, regions):
    return qv_bytes.region_bytes(dims, regions)


def qv_fixed_bytes(d, dims, regions=QV_REGIONS_ALLOWANCE):
    return qv_bytes.fixed_bytes(d, dims, regions)


def qv_points(budget, n_db, d, coord, regions=QV_REGIONS_ALLOWANCE):
    """Cell capacity for the prefix stage and the audit tables: QV_REGIONS_ALLOWANCE region records at the grid's largest PCA
    dimension. The final stage re-sizes each configuration at its own measured region count (qv_det_final.py)."""
    dims = max(x[0] for x in QV_REGIONS)
    return qv_bytes.capacity(budget * n_db * d * coord, d, coord, dims, regions)


def aker_pool_slots_old(budget, n_db, d, coord, k=10):
    """Pool slots under the pre-audit byte model (robustness line)."""
    per_object = OLD_AKER_OBJECT + coord * d
    per_entry = OLD_AKER_ENTRY + coord * d + OLD_AKER_FILTER
    return max(1, int(budget * n_db * d * coord / (per_object + per_entry / k)))


def qv_points_old(budget, n_db, d, coord):
    """QVCache points under the pre-audit byte model (robustness line)."""
    dims = max(x[0] for x in QV_REGIONS)
    regions = max(x[0] * x[1] for x in QV_REGIONS)
    fixed = dims * d * 4 + d * 4 + regions * OLD_QV_REGION
    per_point = coord * d + OLD_QV_TAG + 4 * OLD_QV_GRAPH_R
    points = int((budget * n_db * d * coord - fixed) // per_point)
    return max(QV_N_MINI, points // QV_N_MINI * QV_N_MINI)


def aker_pool_slots_vec(budget, n_db, d, coord, k=10):
    """Pool slots under the vector-only rule (jd's: one native vector per slot, no structure bytes; robustness line)."""
    return max(1, int(budget * n_db))


def qv_points_vec(budget, n_db, d, coord):
    """QVCache points under the vector-only rule: the budget in native vectors (the paper's own sizing)."""
    return max(QV_N_MINI, int(budget * n_db) // QV_N_MINI * QV_N_MINI)


def pool_frac(cell, budget, k=10, old=False, vec=False):
    n_db, d, coord = cell_geometry(cell)
    slots = aker_pool_slots_vec if vec else aker_pool_slots_old if old else aker_pool_slots
    return slots(budget, n_db, d, coord, k) / n_db


def select_aker(cell, budget, T=T0, k=10):
    """Per mode (Aker, Proximity+) the best hit rate among the full-stream runs with retention >= T - AKER_TOL; none: highest
    retention. The runs are the 3 best settings per mode of the prefix stage (aker_tune.py), variants included."""
    d = common.REPO / aker_tune_dir(k) / cell / f"trace_b{budget:g}"
    cand = {"aker": [], "prox": []}
    for f in sorted(d.glob("*.json")):
        sx = aker_series.split(f.stem)
        if not sx:
            continue
        try:
            s = json.loads(f.read_text())["summary"]
        except (KeyError, ValueError):
            continue
        cand[aker_series.parse(sx[0])["mode"]].append(dict(series=sx[0], x=sx[1], hit=s["hit_rate"], ret=s["retention_vs_backend"]))
    pool_file = d / "POOL_FRAC"
    frac = float(pool_file.read_text()) if pool_file.exists() else None
    if frac is None and not common.DRY:
        raise SystemExit(f"{pool_file} missing: the tuning did not record its pool size")
    out = dict(cell=cell, budget=budget, T=T, k=k, labels=LABELS, tol=AKER_TOL, pool_frac=frac,
               runs={m: len(c) for m, c in cand.items()})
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
        merge_tuned(cell, budget, aker=dict(series=out["aker"]["series"], frac=out["aker"]["x"], pool_frac=frac),
                    prox=dict(series=out["prox"]["series"], frac=out["prox"]["x"], pool_frac=frac))
    print(json.dumps({m: out[m] for m in ("aker", "prox")}))
    return out


def timed_aker(mode, cell, budget, T, k, out, stream="trace", old_budget=False, vector_only=False):
    """One timed run of Aker or Proximity+ at the tuned setting: the cache path timed, misses charged DiskANN's measured latency."""
    data = json.loads((common.REPO / tuned_path("aker", cell, budget, T, k)).read_text())
    tuned = data[mode]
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
    sp = aker_series.parse(tuned["series"])
    filt = "".join(f" {k_}={v}" for k_, v in aker_series.env(tuned["series"]).items())
    frac = pool_frac(cell, budget, k, old=old_budget, vec=vector_only) if old_budget or vector_only else data.get("pool_frac")
    if frac is not None:
        sets += [f"aker_real_pool_frac={frac}"]
    if mode == "prox":
        sets += [f"aker_real_prox={tuned['x']}"]
        env = f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={tp}/aker_prox/build/lib:{boost}{filt}"
    else:
        sets += ["aker_real_prox=none", f"aker_real_at={sp['at']:g}", f"aker_real_al={sp['al']:g}"]
        env = (f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={tp}/aker_init/build/lib:{boost} AKER_SHIM=libakershim_init.so "
               f"AKER_INIT_FRAC={tuned['x']}{filt}")
    cmd = common.pin_command(common.run_command(sets).replace("PYTHONPATH=. ", f"PYTHONPATH=. {env} ", 1), "aker" if mode == "aker" else "proximity")
    Path(out).mkdir(parents=True, exist_ok=True)
    print(cmd, flush=True)
    return subprocess.run(cmd, shell=True, cwd=common.REPO).returncode


def qv_cell(cell, budget, k=10, out=None):
    """cell.json of qv_real.py under results/<qv_res>/<cell>/b<budget>: stream, labels, budget in vectors (cache points whose vectors,
    graphs and PCA state cost the byte budget, qv_points); dry: a short stream."""
    import numpy as np
    sys.path.insert(0, str(common.REPO))
    from simulations.approximate_hits.run_e2e_oracle_trace import AKER, WORKLOADS

    res = Path(common.RES)
    prep = res / "online" / cell
    meta = json.loads((prep / "meta.json").read_text())
    p = AKER / WORKLOADS[meta["trace"]]["base"]
    db = p.with_name(p.stem + "-f32.npy")
    out = out or qv_cell_dir(cell, budget, k)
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
    d_dim = int(np.load(prep / "q.npy", mmap_mode="r").shape[1])
    coord = 1 if cell.startswith("spacev") else 4
    capacity = qv_points(budget, n_db, d_dim, coord)
    rel = lambda path: f"/ann/{os.path.relpath(path, common.REPO)}" if Path(path).is_absolute() else f"/ann/{path}"
    cell_json = dict(workload=cell, budget_frac=budget, db=rel(db), q=rel(prep / "q.npy"), top=rel(top), stream="/out/stream.npy",
                     warmup=min(20000, len(stream) // 5), budget=capacity, k=k, n_db=n_db,
                     budget_bytes=int(budget * n_db * d_dim * coord), native_coord_bytes=coord, dim=d_dim)
    (out / "cell.json").write_text(json.dumps(cell_json, indent=1))
    print(cell, budget, cell_json["budget"], "vectors,", len(stream), "requests, warm-up", cell_json["warmup"])


def qv_cell_variant(cell, budget, k, suffix, points):
    """Cell folder b<budget><suffix>: the audited cell's stream and labels at another point count (robustness lines)."""
    import shutil
    src = common.REPO / qv_cell_dir(cell, budget, k)
    dst = src.with_name(src.name + suffix)
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "cell.json").read_text())
    n_db, d, coord = cell_geometry(cell)
    cfg["budget"] = points(budget, n_db, d, coord)
    for name in ("stream.npy", "top.npy"):
        if (src / name).exists():
            shutil.copyfile(src / name, dst / name)
    (dst / "cell.json").write_text(json.dumps(cfg, indent=1))
    print(cell, budget, suffix.strip("_"), cfg["budget"], "points")


def qv_cell_old(cell, budget, k=10):
    qv_cell_variant(cell, budget, k, "_oldbudget", qv_points_old)


def qv_cell_vec(cell, budget, k=10):
    qv_cell_variant(cell, budget, k, "_vectoronly", qv_points_vec)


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
    cell_cfg = json.loads((d / "cell.json").read_text()) if (d / "cell.json").exists() else {}
    out = dict(cell=cell, budget=budget, T=T, k=k, labels=LABELS, tol=QV_TOL, setting=fin["setting"], hit=fin["hit_mean"],
               capacity_points=cell_cfg.get("budget"), budget_bytes=cell_cfg.get("budget_bytes"),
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
    elif cmd == "timed-aker-old":
        return timed_aker(a[0], a[1], float(a[2]), float(a[3]), int(a[4]), a[5], "trace", old_budget=True)
    elif cmd == "timed-aker-vec":
        return timed_aker(a[0], a[1], float(a[2]), float(a[3]), int(a[4]), a[5], "trace", vector_only=True)
    elif cmd == "pool-frac":
        print(f"{pool_frac(a[0], float(a[1]), int(a[2])):.8f}")
    elif cmd == "qv-cell-old":
        qv_cell_old(a[0], float(a[1]), int(a[2]))
    elif cmd == "qv-cell-e00":
        qv_cell(a[0], float(a[1]), 10, Path(common.RES) / E00_RES / a[0] / f"b{float(a[1]):g}")
    elif cmd == "qv-cell-vec":
        qv_cell_vec(a[0], float(a[1]), int(a[2]))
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
