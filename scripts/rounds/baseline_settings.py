"""Settings and helper commands shared by the baseline rounds (p03-aker, p04-qvcache, f08*-scale).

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

import baseline_stamp
import common

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simulations" / "approximate_hits" / "aker_real"))
import aker_series  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simulations" / "approximate_hits"))
import aker_bytes  # noqa: E402
import qv_bytes  # noqa: E402
from aker_bytes import (AKER_ENTRY_BYTES, AKER_FILTER_IDMAP_BYTES, AKER_FILTER_M, AKER_MAP_NODE_BYTES,  # noqa: E402,F401
                        AKER_NEIGHBOR_PTR_BYTES, AKER_SLOT_BYTES, faiss_hnsw_bytes)
from qv_bytes import (QV_REGION_BASE_BYTES, QV_REGIONS_ALLOWANCE, QV_N_MINI, QV_ROW_HEADER_BYTES,  # noqa: E402,F401
                      QV_STATE_COORD_BYTES, QV_TAG_MAP_BYTES)

# ---- decisions (baseline grids) -------------------------------------------------------------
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
QV_CAPS = [20000, 5000, 1000]               # max_regions caps tried next to no cap, at the paper's p and 2 mini-indexes
QV_PCA_RATES = [100, 1]                     # PCA sample checks at the final setting (1 in 100 and all of the 100K-vector file)
# Byte models, the same rule for every system (ReCal's recal accounting included): every stored vector is charged at the data's
# native precision (coord bytes per coordinate: int8 on SPACEV, float32 elsewhere), whatever the implementation stores; all other
# structures are charged at their logical bytes (links, ids, id maps, slots, metadata; no mutexes, allocator headers or growth
# capacity). Sources: vendored Aker (third_party/aker) and the QVCache artifact at 39731c6 (with DiskANN's in-memory index).
# Aker (the shim stores float32, so its real memory is larger on SPACEV; not charged):
#   pooled object: VectorSlot 56 (vptr, header 16, data ptr, 2 aux, state, distance) + pool map node 32 + coord d vector
#   entry: ANNSCacheEntry 80 + neighbors_list 8 k + lookup-table node 32 + query VectorSlot 56 + coord d query vector
#          + filter: coord d vector, faiss HNSW (levels 4, offsets 8, links 4 (2 M + M / (M - 1))), IDMap id 8, reg_map node 32
#   alias (virtual entry, one per approximate hit, Aker build only): ANNSCacheEntry 80 + query VectorSlot 56 + coord d query vector
#          + lookup-table node 32; no neighbor list, pool slot or filter entry
# Entries and aliases per pooled object are measured per cell, budget and K on the tuning prefix (aker_calibrate.py).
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
E00_RES = "qvcache_det_diskann_e00"        # round p02c-qvregions (region-count experiment)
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
BASE_N = 10_000_000       # the headline cell's database; its scaling point uses exact labels like the others
SCALE_N = (1_000_000, 3_000_000, BASE_N, 30_000_000, 100_000_000)
SCALE_Z = ("0.6", "0.99")
SCALE_B = (0.01, 0.1)


def scale_cells():
    return [(f"spacev-aker-{z}-n{n}", b) for n in SCALE_N for z in SCALE_Z for b in SCALE_B]


def scale_parent(cell):
    """'spacev-aker-0.6' of 'spacev-aker-0.6-n1000000': the 10M cell the prefix is a smaller or larger copy of."""
    return re.sub(r"-n\d+$", "", cell)


def scale_split(cell):
    """('0.6', 1000000) of 'spacev-aker-0.6-n1000000'."""
    m = re.match(r"spacev-aker-([0-9.]+)-n(\d+)$", cell)
    return m.group(1), int(m.group(2))


# cells of Phase 1 with their budgets (decision budget first), T-sweep and vary-k cells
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


def labels_of(cell):
    """Label source of a cell: the scaling prefixes have no DiskANN index and use the exact top-500 lists (the reference
    design's Fig. 23). Their results sit under the same folders as the others, which are told apart by cell name."""
    return "exact" if re.search(r"-n\d+$", cell) else LABELS


def dry_tag():
    """Dry tag plus RECAL_AKER_TAG: a rerun round sets it to keep its tuning and tuned files apart from earlier rounds'."""
    return common.dry_tag() + os.environ.get("RECAL_AKER_TAG", "")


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


INFEASIBLE_FILE = "infeasible.json"


def qv_infeasible(cell, budget, k=10):
    """The infeasible record of a QVCache cell (fixed bytes exceed the budget), None when the cell is feasible; plots mark it hollow."""
    f = qv_cell_dir(cell, budget, k) / INFEASIBLE_FILE
    return json.loads(f.read_text()) if f.exists() else None


def write_infeasible(out, cell, budget, k, err):
    (Path(out) / INFEASIBLE_FILE).write_text(json.dumps(
        dict(cell=cell, budget_frac=budget, k=k, budget_bytes=int(err.budget_bytes), fixed_bytes=err.fixed, dims=err.dims,
             regions=err.regions, reason=str(err)), indent=1))


def qv_cell_dir(cell, budget, k=10):
    return Path(common.RES) / qv_res(k) / cell / f"b{budget:g}"


def model_digest():
    """Digest of the byte-model constants, so a changed model never reuses a pool size or a tuning."""
    consts = {n: getattr(aker_bytes, n) for n in dir(aker_bytes) if n.startswith("AKER_")}
    consts.update({n: getattr(qv_bytes, n) for n in dir(qv_bytes) if n.startswith("QV_")})
    return baseline_stamp.digest(consts)


def aker_stamp(cell, budget, k=10):
    """What an Aker tuning folder must have been made with to be reused (the T sweep shares it)."""
    dry = common.DRY
    stamp = dict(kind="aker", cell=cell, budget=budget, k=k, labels=labels_of(cell), dry=dry,
                prefix=AKER_PREFIX_DRY if dry else AKER_PREFIX, max_requests=common.DRY_QUERIES if dry else None,
                prox=DRY_AKER["prox"] if dry else PROX_GRID, init=DRY_AKER["init"] if dry else INIT_GRID,
                alpha_t=DRY_AKER["alpha_t"] if dry else ALPHA_T, model=model_digest())
    if k == 100:
        stamp["backend"] = "k100"
    return stamp


def qv_stamp(cell, budget, k=10):
    dry = common.DRY
    stamp = dict(kind="qvcache", cell=cell, budget=budget, k=k, labels=labels_of(cell), dry=dry, max_queries=common.DRY_QUERIES if dry else None,
                prefix=qv_prefix(), regions=QV_REGIONS, grid=baseline_stamp.digest(qv_grid()), model=model_digest())
    if k == 100:
        stamp["backend"] = "k100"
    return stamp


def aker_tune_marker(cell, budget, T=T0, k=10):
    """Done marker of an Aker tuning: its name carries the stamp digest, so a marker of another round, grid or budget never matches."""
    return f"{calib_dir(cell, budget, k)}/TUNED_T{T:g}_{baseline_stamp.digest(aker_stamp(cell, budget, k))}"


def qv_cell_marker(cell, budget, k=10):
    return f"{qv_cell_dir(cell, budget, k)}/CELL_{baseline_stamp.digest(qv_stamp(cell, budget, k))}"


def aker_build_marker():
    """Done marker of the Aker build: named by the digest of the sources it builds."""
    real = common.REPO / "simulations" / "approximate_hits" / "aker_real"
    files = [real / n for n in ("patch_filter_ef.py", "build.sh", "build_init.sh", "aker_shim.cc")]
    files.append(Path(__file__).parent / "baseline_build_aker.sh")
    dig = baseline_stamp.digest([f.read_text() if f.exists() else "" for f in files])
    return f"simulations/approximate_hits/aker_real/aker_filter_ef.{dig}.built"


def aker_build_command():
    """Build step command: the build script, then the digest-named done marker."""
    return f"bash scripts/rounds/baseline_build_aker.sh && touch {aker_build_marker()}"


def quarantine_tuned(kind, cell, budget, k):
    """Renames the tuned-setting files of this cell, budget and K aside (their tuning folder was stale)."""
    folder = common.REPO / tuned_path(kind, cell, budget, T0, k).parent
    for f in sorted(folder.glob(f"{kind}_{cell}_b{budget:g}_T*_k{k}.json")):
        f.rename(f.with_name(f.name + ".stale"))


def ensure_aker_dir(cell, budget, k=10):
    kept = baseline_stamp.ensure_dir(common.REPO / calib_dir(cell, budget, k), aker_stamp(cell, budget, k))
    if not kept:
        quarantine_tuned("aker", cell, budget, k)
    return kept


def merge_tuned(cell, budget, **parts):
    """The stationary (T 0.9, k 10) settings of every cell in one file for the Phase 1 and 5 rounds: RES/baselines/tuned_settings.json,
    keyed '<cell>|<budget>'. Dry runs do not touch it."""
    if common.DRY or os.environ.get("RECAL_AKER_TAG"):
        return
    path = common.REPO / common.RES / "baselines" / "tuned_settings.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data.setdefault(f"{cell}|{budget:g}", {}).update(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)


def backend_file(cell, k=10):
    """DiskANN answers used as labels. k = 100 reads the deep k = 100 file (k = 1 and 5 reuse the k = 10 one, as p09-vark)."""
    return f"{common.RES}/backends/{cell}{'-k100' if k == 100 else ''}/diskann.npz"


def qv_grid():
    """(D, mini, p, pca_dim, buckets, max_regions); max_regions 0 is no cap."""
    g = [(D, m, p, dims, bk, 0) for (dims, bk) in QV_REGIONS for D in QV_D for m in QV_MINI for p in QV_P]
    g += [(D, 2, p, 16, 8, 0) for D, p in QV_P_EXTRA]
    g += [(D, 2, 0.9, dims, bk, cap) for (dims, bk) in QV_REGIONS for D in QV_D for cap in QV_CAPS]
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
    cmd = (f"{common.PY} scripts/rounds/baseline_settings.py stamp-aker {cell} {budget:g} {k} && "
           f"export AKER_POOL_FRAC=$({common.PY} scripts/rounds/baseline_settings.py pool-frac {cell} {budget:g} {k}) && "
           f"test -n \"$AKER_POOL_FRAC\" && mkdir -p $(dirname {pool}) && echo $AKER_POOL_FRAC > {pool} && "
           f"{env}{common.PY} simulations/approximate_hits/aker_real/aker_tune.py {cell}:{budget:g} --workers {TUNE_WORKERS.get(fam, 8)} "
           f"--no-pin --target {T - AKER_TOL:g} --rounds {rounds} --k {k} --prox-grid {' '.join(map(str, prox))} "
           f"--init-grid {' '.join(map(str, init))} --alpha-t {' '.join(map(str, at))}")
    if labels_of(cell) == "diskann":
        cmd += f" --backend-file {backend_file(cell, k)} --backend-target 0.95"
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


def aker_object_bytes(d, coord):
    """One pooled neighbor: slot, pool map node and the vector at native precision."""
    return aker_bytes.object_bytes(d, coord)


def aker_entry_bytes(d, coord, k=10):
    """One cache entry: entry struct, neighbor pointer list, lookup node, query slot and vector, and its share of the filter."""
    return aker_bytes.entry_bytes(d, coord, k)


def aker_alias_bytes(d, coord):
    """One alias: the entry an approximate hit creates and links to its root (Aker build only)."""
    return aker_bytes.alias_bytes(d, coord)


def aker_pool_slots(budget, n_db, d, coord, k, ratios, aker=True):
    """Pool slots whose full cache, entries, aliases and filter included, costs M (coord: bytes of the native coordinate that
    M is made of). ratios: measured entries and aliases per pooled object (aker_bytes.ratios_of)."""
    return aker_bytes.pool_slots(budget * n_db * d * coord, d, coord, k, ratios, aker)


def aker_bytes_check(status_text, d, coord, k, budget_bytes, aker=True, tol=0.05):
    """Logical bytes of a finished run's cache against M: charged bytes, ratio and whether they are within tol above M."""
    charged = aker_bytes.bytes_of(aker_bytes.parse_status(status_text), d, coord, k, aker)
    return dict(charged_bytes=int(charged), budget_bytes=int(budget_bytes), ratio=charged / budget_bytes, tol=tol,
                within=charged <= budget_bytes * (1 + tol))


def qv_point_bytes(d, coord):
    return qv_bytes.point_bytes(d, coord)


def qv_region_bytes(dims, regions):
    return qv_bytes.region_bytes(dims, regions)


def qv_fixed_bytes(d, dims, regions=QV_REGIONS_ALLOWANCE):
    return qv_bytes.fixed_bytes(d, dims, regions)


def qv_points(budget, n_db, d, coord, regions=QV_REGIONS_ALLOWANCE, cell=""):
    """Cell capacity for the prefix stage and the audit tables: QV_REGIONS_ALLOWANCE region records at the grid's largest PCA
    dimension. The final stage re-sizes each configuration at its own measured region count (qv_det_final.py)."""
    dims = max(x[0] for x in QV_REGIONS)
    return qv_bytes.capacity(budget * n_db * d * coord, d, coord, dims, regions, cell=cell)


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
    """Pool slots under the vector-only rule (the reference rule: one native vector per slot, no structure bytes; robustness line)."""
    return max(1, int(budget * n_db))


def qv_points_vec(budget, n_db, d, coord):
    """QVCache points under the vector-only rule: the budget in native vectors (the paper's own sizing)."""
    return max(QV_N_MINI, int(budget * n_db) // QV_N_MINI * QV_N_MINI)


NOMINAL_RATIOS = dict(entries_per_object=0.2, aliases_per_object=0.0)   # pool of the calibration run only


def calib_dir(cell, budget, k=10):
    return aker_tune_dir(k) / cell / f"trace_b{budget:g}"


def calib_stamp(cell, budget, k, n_db):
    prefix = common.DRY_QUERIES if common.DRY else AKER_PREFIX
    return dict(cell=cell, budget=budget, k=k, n_db=n_db, prefix=prefix, labels=labels_of(cell), model=model_digest())


def calibrated_ratios(cell, budget, k=10):
    """Entries and aliases per pooled object of the cell at this K: the stored calibration when its stamp matches, else a new
    prefix run at a nominal pool."""
    import aker_calibrate
    ensure_aker_dir(cell, budget, k)
    n_db, d, coord = cell_geometry(cell)
    out = common.REPO / calib_dir(cell, budget, k)
    stamp = calib_stamp(cell, budget, k, n_db)
    found = aker_calibrate.load(out, stamp)
    if found is not None:
        return found
    nominal = aker_pool_slots(budget, n_db, d, coord, k, NOMINAL_RATIOS) / n_db
    prefix = stamp["prefix"]
    cmd = aker_calibrate.eval_cmd(common.PY, common.REPO, f"simulations/approximate_hits/results/online/{cell}", budget, k,
                                  out / "calib_run.json", nominal, prefix, backend_file(cell, k) if labels_of(cell) == "diskann" else None)
    return aker_calibrate.calibrate(stamp, out, cmd, aker_calibrate.eval_env(os.environ.get("TP", TP), common.REPO), common.REPO)


def pool_frac(cell, budget, k=10, old=False, vec=False):
    n_db, d, coord = cell_geometry(cell)
    if vec:
        return aker_pool_slots_vec(budget, n_db, d, coord, k) / n_db
    if old:
        return aker_pool_slots_old(budget, n_db, d, coord, k) / n_db
    scale = float(os.environ.get("RECAL_POOL_SCALE", 1))
    return scale * aker_pool_slots(budget, n_db, d, coord, k, calibrated_ratios(cell, budget, k)) / n_db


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
    out = dict(cell=cell, budget=budget, T=T, k=k, labels=labels_of(cell), tol=AKER_TOL, pool_frac=frac,
               stamp=baseline_stamp.digest(aker_stamp(cell, budget, k)), runs={m: len(c) for m, c in cand.items()})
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


def timed_aker(mode, cell, budget, T, k, out, stream="trace", old_budget=False, vector_only=False, timed=True, shim_dir=None,
               filter_env=None, max_queries=None, pool_scale=1.0, backend_labels=None, tuned_override=None):
    """One run of Aker or Proximity+ at the tuned setting: timed (the cache path timed, misses charged DiskANN's measured latency)
    or untimed (hit rate and recall only). pool_scale shrinks the tuned pool (a rerun that must fit its byte budget).
    backend_labels: answers file scored against instead of DiskANN's; tuned_override: {series, x} replacing the stored setting."""
    data = json.loads((common.REPO / tuned_path("aker", cell, budget, T, k)).read_text())
    if data.get("stamp") != baseline_stamp.digest(aker_stamp(cell, budget, k)):
        raise SystemExit(f"{tuned_path('aker', cell, budget, T, k)} is not stamped for this grid and budget: rerun its tuning")
    tuned = tuned_override or data[mode]
    sets = ["preset=final"] + common.base_sets(cell, budget, out, max_queries, 1, seed=0, design_ef1=True)
    lat = f"{common.RES}/timing_v6/{cell}/backend_s50_lat.npy"
    shifted = f"{common.RES}/timing_v6/{cell}/backend_s50_{stream}_lat.npy"
    if stream != "trace" and (common.REPO / shifted).exists():
        lat = shifted
    sets += ["method=aker", "aker_real=True", "aker_real_delta=0", "mini_cache_share=0", "debt_budget=none", f"k={k}",
             f"stream={stream}"]
    if timed:
        sets += [f"timing_compose={lat}", "timing_every=1", "timing_compose_every=50"]
    if k == 100:           # DiskANN at its k = 100 search list: answers (and latency when timed)
        sets += [f"backend_file={backend_file(cell, 100)}"]
        if timed:
            sets += [f"timing_compose={common.RES}/timing_v6/{cell}-k100/backend_s50_lat.npy"]
    if backend_labels:
        sets += [f"backend_file={backend_labels}", "backend_target=0.95"]
    for f in [x.split("=", 1)[1] for x in sets if x.startswith("timing_compose=")]:
        common.require_own_latency(f)
    tp = os.environ.get("TP", str(TP))
    boost = f"{tp}/boost-install/lib:{tp}/faiss-install/lib64"
    sp = aker_series.parse(tuned["series"])
    filt = "".join(f" {k_}={v}" for k_, v in (aker_series.env(tuned["series"]) if filter_env is None else filter_env).items())
    shim = f" AKER_SHIM_DIR={shim_dir}" if shim_dir else ""
    frac = pool_frac(cell, budget, k, old=old_budget, vec=vector_only) if old_budget or vector_only else data.get("pool_frac")
    if frac is not None:
        sets += [f"aker_real_pool_frac={frac * pool_scale}"]
    if mode == "prox":
        sets += [f"aker_real_prox={tuned['x']}"]
        env = f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={tp}/aker_prox/build/lib:{boost}{shim}{filt}"
    else:
        sets += ["aker_real_prox=none", f"aker_real_at={sp['at']:g}", f"aker_real_al={sp['al']:g}"]
        env = (f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={tp}/aker_init/build/lib:{boost} AKER_SHIM=libakershim_init.so "
               f"AKER_INIT_FRAC={tuned['x']}{shim}{filt}")
    cmd = common.pin_command(common.run_command(sets).replace("PYTHONPATH=. ", f"PYTHONPATH=. {env} ", 1), "aker" if mode == "aker" else "proximity")
    Path(out).mkdir(parents=True, exist_ok=True)
    print(cmd, flush=True)
    rc = subprocess.run(cmd, shell=True, cwd=common.REPO).returncode
    if rc == 0 and not (old_budget or vector_only) and (Path(out) / "aker.json").exists():
        write_bytes_check(cell, budget, k, mode, Path(out))
    return rc


def write_bytes_check(cell, budget, k, mode, out):
    """bytes_check.json next to aker.json: the logical bytes of the cache at the end of the stream against M. The pool was sized
    from prefix ratios, so a cache above M by more than the tolerance is flagged, not silently trusted."""
    run = json.loads((out / "aker.json").read_text())
    status = run.get("aker_final_status")
    n_db, d, coord = cell_geometry(cell)
    if status is None:
        raise SystemExit(f"{out / 'aker.json'} has no aker_final_status: the byte check cannot run")
    check = aker_bytes_check(status, d, coord, k, budget * n_db * d * coord, aker=mode == "aker", tol=0.0)
    (out / "bytes_check.json").write_text(json.dumps(dict(cell=cell, budget=budget, k=k, mode=mode, **check), indent=1))
    if not check.get("within", False):
        print(f"WARNING bytes check {cell} b{budget:g} k{k} {mode}: {check}", flush=True)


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
    if not baseline_stamp.ensure_dir(out, qv_stamp(cell, budget, k)):
        quarantine_tuned("qvcache", cell, budget, k)
    if labels_of(cell) == "diskann":
        np.save(out / "top.npy", np.load(backend_file(cell, k))["answer_0.95"])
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
    infeasible = out / INFEASIBLE_FILE
    infeasible.unlink(missing_ok=True)
    try:
        capacity = qv_points(budget, n_db, d_dim, coord, cell=f"{cell}:b{budget:g}")
    except qv_bytes.InfeasibleBudget as e:
        write_infeasible(out, cell, budget, k, e)
        raise SystemExit(str(e))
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
    out = dict(cell=cell, budget=budget, T=T, k=k, labels=labels_of(cell), tol=QV_TOL, setting=fin["setting"], hit=fin["hit_mean"],
               capacity_points=cell_cfg.get("budget"), budget_bytes=cell_cfg.get("budget_bytes"),
               ret=fin["retention_mean"], meets=fin["meets_target_fresh"],
               args={x: a[x] for x in ("D", "mini", "p", "pca_dim", "buckets", "memory_L", "strategy", "max_regions",
                                                          "capacity", "regions_charged") if x in a})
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
    elif cmd == "untimed-aker":
        return timed_aker(a[0], a[1], float(a[2]), float(a[3]), int(a[4]), a[5], a[6] if len(a) > 6 else "trace", timed=False)
    elif cmd == "timed-aker-vec":
        return timed_aker(a[0], a[1], float(a[2]), float(a[3]), int(a[4]), a[5], "trace", vector_only=True, timed=False)
    elif cmd == "stamp-aker":
        print("kept" if ensure_aker_dir(a[0], float(a[1]), int(a[2])) else "fresh")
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
