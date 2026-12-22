"""p04-qvcache: the deterministic QVCache baseline on the final cells (Phase 7): build and determinism check, tuning grid on a stream
prefix (qv_det_tune), refinement (qv_det_refine), the best settings on the full stream (qv_det_final), the timed rerun, and the
paper's untuned settings (qv_untuned). On the six decision cells also the T sweep (final_T<T>.json and its timed rerun) and, on the
vary-k cells, the whole pipeline at k = 1 / 5 / 100. Grids, selection floor, byte basis and label source: baseline_settings.py.
After the tuning, on the decision cells, qv_det_pca.py repeats the final setting with other PCA sample rates.
Tuned settings for the other rounds: baseline_settings.tuned_path("qvcache", cell, budget, T, k).
Needs Docker and a few GB for the image; QVCache runs in the container, pinned to QV_TUNE_CPUSET while tuning and QV_TIMED_CPUSET
when timed (both outside the cores of the timed cache-path blocks)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "p04-qvcache"
DIR = "third_party_patches/qvcache-det"
BUILD_MARKER = f"{common.RES}/qvcache_det/ok"
SETTINGS = f"{common.PY} scripts/rounds/baseline_settings.py"
SIM = f"{common.PY} simulations/approximate_hits"
# marker suffix of the T-sweep steps, which now refine at T - tol like Aker: finals made without it are not reused
SWEEP_GEN = "_g2"


def cells(dataset):
    return bs.BUDGETS.get(dataset, [])


def jobs(dataset, cell, budget, threads):
    return []


def variants(cell, budget):
    out = []
    if (cell, budget) in bs.DECISION:
        out += [(t, 10) for t in (bs.TSWEEP_T[:1] if common.DRY else bs.TSWEEP_T)]
    if (cell, budget) in bs.VARYK_CELLS or common.DRY:
        out += [(bs.T0, k) for k in (bs.VARYK_K[1:2] if common.DRY else bs.VARYK_K)]
    return out


def workers(dataset):
    return 2 if common.DRY else bs.TUNE_WORKERS.get(dataset, 8)


def final_name(T):
    return "final.json" if abs(T - bs.T0) < 1e-9 else f"final_T{T:g}.json"


def final_args(T):
    tail = "" if abs(T - bs.T0) < 1e-9 else f" --target {T:g}"
    return f"{tail} --tol {bs.QV_TOL:g} --prefix _q{bs.qv_prefix()}"


def pipeline(dataset, cell, budget, k):
    """Cell file, stage 1, refinement, full-stream runs at T = 0.9 for one k."""
    key = f"{cell}_b{budget:g}" + ("" if k == 10 else f"_k{k}")
    c = f"{cell}:{budget:g}"
    d = bs.qv_cell_dir(cell, budget, k)
    tune_env = bs.qv_env(k, bs.QV_TUNE_CPUSET)
    grid = json.dumps(bs.qv_grid()[:2] if common.DRY else bs.qv_grid())
    w = workers(dataset)
    return [
        (f"{key}_cell", f"{SETTINGS} qv-cell {cell} {budget:g} {k} && touch {bs.qv_cell_marker(cell, budget, k)}",
         bs.qv_cell_marker(cell, budget, k), []),
        (f"{key}_tune", f"{tune_env} QV_GRID_JSON='{grid}' {SIM}/qv_det_tune.py {c} --workers {w} --max-queries {bs.qv_prefix()}",
         str(d / "runs" / "TUNED"), []),
        (f"{key}_refine", f"{tune_env} {SIM}/qv_det_refine.py {c} --workers {w} --target {bs.T0 - bs.QV_TOL:g}",
         str(d / "runs" / "REFINED"), []),
        (f"{key}_final", f"{tune_env} {SIM}/qv_det_final.py {c} --workers {w}{final_args(bs.T0)}", str(d / "final.json"),
         [str(d / "final.json")]),
    ]


def post_build():
    """The build and determinism check step (skipped once its marker exists)."""
    return ("build_qvcache", f"command -v docker && docker info > /dev/null && QV_DIR={bs.QV_DIR} bash {DIR}/build.sh && "
            f"{common.PY} {DIR}/check_determinism.py --qv-dir {bs.QV_DIR} && mkdir -p {common.RES}/qvcache_det && touch {BUILD_MARKER}",
            BUILD_MARKER, [])


def post(dataset, cell, budget, threads):
    steps = [post_build()]
    for T, k in [(bs.T0, 10)] + variants(cell, budget):
        key = f"{cell}_b{budget:g}" + ("" if k == 10 else f"_k{k}")
        d = bs.qv_cell_dir(cell, budget, k)
        c = f"{cell}:{budget:g}"
        if T == bs.T0:
            base = pipeline(dataset, cell, budget, k)
            # the tuning scripts mark themselves done through the marker files touched after them
            steps += [(n, f"{cmd} && touch {m}" if n.endswith(("_tune", "_refine")) else cmd, m, keep) for n, cmd, m, keep in base]
            steps.append((f"{key}_tuned", f"{SETTINGS} tuned-qv {cell} {budget:g} {T:g} {k}", str(bs.tuned_path("qvcache", cell, budget, T, k)),
                          [str(bs.tuned_path("qvcache", cell, budget, T, k))]))
        else:
            env = bs.qv_env(k, bs.QV_TUNE_CPUSET)
            refined = d / "runs" / f"REFINED_T{T:g}{SWEEP_GEN}"
            finished = d / f"FINAL_T{T:g}{SWEEP_GEN}"
            tuned = bs.tuned_path("qvcache", cell, budget, T, k)
            steps.append((f"{key}_refine_T{T:g}", f"{env} {SIM}/qv_det_refine.py {c} --workers {workers(dataset)} "
                          f"--target {T - bs.QV_TOL:g} && touch {refined}", str(refined), []))
            steps.append((f"{key}_final_T{T:g}", f"{env} {SIM}/qv_det_final.py {c} --workers {workers(dataset)}{final_args(T)} "
                          f"&& touch {finished}", str(finished), [str(d / final_name(T))]))
            steps.append((f"{key}_tuned_T{T:g}", f"{SETTINGS} tuned-qv {cell} {budget:g} {T:g} {k} && touch {d}/TUNED_T{T:g}{SWEEP_GEN}",
                          f"{d}/TUNED_T{T:g}{SWEEP_GEN}", [str(tuned)]))
        tail = "" if T == bs.T0 else f"_T{T:g}{SWEEP_GEN}"
        env = bs.qv_env(k, bs.QV_TIMED_CPUSET)
        steps.append((f"{key}_timed{tail}", f"{env} {SIM}/qv_det_final.py {c} --workers 1 --timed{final_args(T)}",
                      f"{d}/TIMED{tail}", []))
        steps[-1] = (steps[-1][0], f"{steps[-1][1]} && touch {d}/TIMED{tail}", steps[-1][2], steps[-1][3])
    if (cell, budget) in bs.DECISION:
        d = bs.qv_cell_dir(cell, budget)
        rates = " ".join(map(str, bs.QV_PCA_RATES[:1] if common.DRY else bs.QV_PCA_RATES))
        steps.append((f"{cell}_b{budget:g}_pcacheck", f"{bs.qv_env(10, bs.QV_TUNE_CPUSET)} {SIM}/qv_det_pca.py {cell}:{budget:g} --rates {rates}",
                      str(d / "pca_check.json"), [str(d / "pca_check.json")]))
    if (cell, budget) in bs.ROBUST:
        steps += old_budget_steps(cell, budget)
    if (cell, budget) in bs.DECISION:
        steps += vec_steps(cell, budget)
    steps.append((f"{cell}_b{budget:g}_untuned", f"{SETTINGS} qv-untuned {cell} {budget:g} 10",
                  str(bs.qv_cell_dir(cell, budget) / "untuned.json"), [str(bs.qv_cell_dir(cell, budget) / "untuned.json")]))
    return steps


def old_budget_steps(cell, budget):
    """Robustness line: the tuned setting on the full stream at the pre-audit point count; old_budget.json next to final.json."""
    d = bs.qv_cell_dir(cell, budget)
    key = f"{cell}_b{budget:g}"
    return [(f"{key}_oldcell", f"{SETTINGS} qv-cell-old {cell} {budget:g} 10", f"{d}_oldbudget/cell.json", []),
            (f"{key}_oldbudget", f"{bs.qv_env(10, bs.QV_TIMED_CPUSET)} {SIM}/qv_det_old.py {cell}:{budget:g}",
             str(d / "old_budget.json"), [str(d / "old_budget.json")])]


def vec_steps(cell, budget):
    """Robustness line: the tuned setting on the full stream under the vector-only rule; vector_only.json next to final.json."""
    d = bs.qv_cell_dir(cell, budget)
    key = f"{cell}_b{budget:g}"
    return [(f"{key}_veccell", f"{SETTINGS} qv-cell-vec {cell} {budget:g} 10", f"{d}_vectoronly/cell.json", []),
            (f"{key}_vecbudget", f"{bs.qv_env(10, bs.QV_TIMED_CPUSET)} {SIM}/qv_det_old.py {cell}:{budget:g} vectoronly",
             str(d / "vector_only.json"), [str(d / "vector_only.json")])]


def expected(dataset, cell, budget):
    out = []
    for T, k in [(bs.T0, 10)] + variants(cell, budget):
        d = bs.qv_cell_dir(cell, budget, k)
        out += [str(d / final_name(T)), str(bs.tuned_path("qvcache", cell, budget, T, k)), str(d / "runs")]
    out.append(str(bs.qv_cell_dir(cell, budget) / "untuned.json"))
    if (cell, budget) in bs.DECISION:
        out.append(str(bs.qv_cell_dir(cell, budget) / "pca_check.json"))
    if (cell, budget) in bs.ROBUST:
        out.append(str(bs.qv_cell_dir(cell, budget) / "old_budget.json"))
    if (cell, budget) in bs.DECISION:
        out.append(str(bs.qv_cell_dir(cell, budget) / "vector_only.json"))
    return out
