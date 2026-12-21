"""p03-aker: Aker and Proximity+ tuned on the final cells (Phase 7), then timed at the tuned settings.

Every step is a post step (serial; the tuner parallelizes its own runs). Per cell and budget: tune at T = 0.9, select, time Aker and
Proximity+; on the six decision cells also the T sweep and, on the vary-k cells, k = 1 / 5 / 100; the four drift cells also time the
tuned settings on the drift stream. Grids, selection floor and label source are the constants of baseline_settings.py.
Tuned settings for the other rounds: baseline_settings.tuned_path("aker", cell, budget, T, k)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "p03-aker"
BUILD_MARKER = "simulations/approximate_hits/aker_real/aker_filter_ef.built"
SETTINGS = f"{common.PY} scripts/rounds/baseline_settings.py"


def cells(dataset):
    return bs.BUDGETS.get(dataset, [])


def jobs(dataset, cell, budget, threads):
    return []


def variants(cell, budget):
    """(T, k) pairs after the stationary one: the T sweep on decision cells, vary k on its cells (a dry run: one of each)."""
    out = []
    if (cell, budget) in bs.DECISION:
        out += [(t, 10) for t in (bs.TSWEEP_T[:1] if common.DRY else bs.TSWEEP_T)]
    if (cell, budget) in bs.VARYK_CELLS or common.DRY:
        out += [(bs.T0, k) for k in (bs.VARYK_K[1:2] if common.DRY else bs.VARYK_K)]
    return out


def tune_marker(cell, budget, T, k):
    return f"{bs.aker_tune_dir(k)}/{cell}/trace_b{budget:g}/TUNED_T{T:g}"


def out_dir(dataset, cell, budget, T, k, mode, stream="trace"):
    tail = ("" if stream == "trace" else f"_{stream}") + ("" if T == bs.T0 else f"_T{T:g}") + ("" if k == 10 else f"_k{k}")
    return common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_{mode}_timed{tail}" / "out"


def timed_step(dataset, cell, budget, T, k, mode, stream="trace"):
    out = out_dir(dataset, cell, budget, T, k, mode, stream)
    tail = ("" if stream == "trace" else f"_{stream}") + ("" if T == bs.T0 else f"_T{T:g}") + ("" if k == 10 else f"_k{k}")
    cmd = f"{SETTINGS} timed-aker {mode} {cell} {budget:g} {T:g} {k} {out} {stream}"
    return (f"{cell}_b{budget:g}_{mode}_timed{tail}", cmd, str(out / "aker.json"), [])


def old_budget_out(dataset, cell, budget, mode):
    return common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_{mode}_oldbudget" / "out"


def old_budget_step(dataset, cell, budget, mode):
    """Robustness line: the audited run's tuned setting on the full stream at the pre-audit pool size."""
    out = old_budget_out(dataset, cell, budget, mode)
    return (f"{cell}_b{budget:g}_{mode}_oldbudget", f"{SETTINGS} timed-aker-old {mode} {cell} {budget:g} {bs.T0:g} 10 {out}",
            str(out / "aker.json"), [])


def vec_out(dataset, cell, budget, mode):
    return common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_{mode}_vectoronly" / "out"


def vec_step(dataset, cell, budget, mode):
    """Robustness line: the audited run's tuned setting on the full stream under the vector-only rule (pool = budget x N)."""
    out = vec_out(dataset, cell, budget, mode)
    return (f"{cell}_b{budget:g}_{mode}_vectoronly", f"{SETTINGS} timed-aker-vec {mode} {cell} {budget:g} {bs.T0:g} 10 {out}",
            str(out / "aker.json"), [])


def tune_steps(cell, budget, T, k):
    tail = ("" if T == bs.T0 else f"_T{T:g}") + ("" if k == 10 else f"_k{k}")
    marker = tune_marker(cell, budget, T, k)
    key = f"{cell}_b{budget:g}"
    return [(f"{key}_tune{tail}", f"{bs.aker_tune_cmd(cell, budget, T, k)} && touch {marker}", marker, []),
            (f"{key}_select{tail}", f"{SETTINGS} select-aker {cell} {budget:g} {T:g} {k}", str(bs.tuned_path("aker", cell, budget, T, k)),
             [str(bs.tuned_path("aker", cell, budget, T, k))])]


def post(dataset, cell, budget, threads):
    steps = [("build_aker", f"bash scripts/rounds/baseline_build_aker.sh", BUILD_MARKER, [])]
    for T, k in [(bs.T0, 10)] + variants(cell, budget):
        steps += tune_steps(cell, budget, T, k)
        steps += [timed_step(dataset, cell, budget, T, k, mode) for mode in ("aker", "prox")]
    if cell in bs.DRIFT and (cell, budget) in bs.DECISION:
        st = bs.DRIFT[cell]
        steps += [timed_step(dataset, cell, budget, bs.T0, 10, mode, st) for mode in ("aker", "prox")]
    if (cell, budget) in bs.ROBUST:
        steps += [old_budget_step(dataset, cell, budget, mode) for mode in ("aker", "prox")]
    if (cell, budget) in bs.DECISION:
        steps += [vec_step(dataset, cell, budget, mode) for mode in ("aker", "prox")]
    return steps


def expected(dataset, cell, budget):
    """Files a full run leaves for this cell and budget (relative to the repo, or absolute under the runs folder)."""
    out = []
    for T, k in [(bs.T0, 10)] + variants(cell, budget):
        out.append(str(bs.tuned_path("aker", cell, budget, T, k)))
        out += [str(out_dir(dataset, cell, budget, T, k, mode) / "aker.json") for mode in ("aker", "prox")]
    if cell in bs.DRIFT and (cell, budget) in bs.DECISION:
        out += [str(out_dir(dataset, cell, budget, bs.T0, 10, mode, bs.DRIFT[cell]) / "aker.json") for mode in ("aker", "prox")]
    if (cell, budget) in bs.ROBUST:
        out += [str(old_budget_out(dataset, cell, budget, mode) / "aker.json") for mode in ("aker", "prox")]
    if (cell, budget) in bs.DECISION:
        out += [str(vec_out(dataset, cell, budget, mode) / "aker.json") for mode in ("aker", "prox")]
    return out
