"""pbcc2-qvcache-retune: QVCache retuned where the prefix runs were sized differently from the full runs, and the extended confirm
for cells labelled "no setting meets the target".

Retune cells: every prefix run is charged like its full-stream run (QV_CHARGE_REGIONS=1: capacity at the setting's PCA dimension and
the measured or capped region count, region_counts.json from qv_region_counts.py). Same grid and refinement as p04-qvcache. The
full-stream confirm takes the top 3 by prefix hit rate; the cells that are labelled "no setting" (UNTIL_FLOOR) keep confirming in
prefix order until one meets the floor (qv_det_final.py --until-floor). Output under tagged folders (RECAL_AKER_TAG), so earlier
results are not touched. Then the timed rerun only if the result changed (changed_timed.py).

Extended-confirm cells (not retuned): qv_det_final.py --until-floor on the existing prefix runs of the old folders, adding full-stream
runs there and writing final_ext.json beside final.json. With no prefix runs the step fails and nothing is regenerated."""
import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "pbcc2-qvcache-retune"
HERE = f"scripts/rounds/{RUN}"
SIM = f"{common.PY} simulations/approximate_hits"
SETTINGS = f"{common.PY} scripts/rounds/baseline_settings.py"
SUFFIX = "_ext"
# no-setting cells first, then by size of the charge mismatch
RETUNE = {
    "spacev": [("spacev-aker-0.99", 0.03), ("spacev-aker-0.6", 0.03), ("spacev-aker-0.6", 0.1), ("spacev-aker-0.99", 0.1),
               ("spacev-aker-0.6", 0.01), ("spacev-aker-0.99", 0.01)],
    "laion": [("rc-diffusiondb", 0.01)],
    "medrag": [("medrag-ip-100k", 0.001), ("medrag-ip-100k", 0.003)],
}
ALL_UNTIL_FLOOR = False
UNTIL_FLOOR = {("spacev-aker-0.99", 0.03), ("spacev-aker-0.6", 0.03), ("spacev-aker-0.6", 0.1), ("spacev-aker-0.99", 0.1)}
EXTENDED = {
    "laion": [("rc-diffusiondb", 0.03)],
    "medrag": [("medrag-ip-100k", 0.0003)],
    "triviaqa": [("triviaqa-ip-0.99", 0.003)],
}


def _p04():
    spec = importlib.util.spec_from_file_location("p04_jobs", Path(__file__).parent.parent / "p04-qvcache" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P04 = _p04()


@contextlib.contextmanager
def untagged():
    """The folders of the earlier (real) rounds: RECAL_AKER_TAG unset and no dry suffix, so a dry run reads them only."""
    tag = os.environ.pop("RECAL_AKER_TAG", None)
    dry, common.DRY = common.DRY, False
    try:
        yield
    finally:
        common.DRY = dry
        if tag is not None:
            os.environ["RECAL_AKER_TAG"] = tag


def cells(dataset):
    """Retune cells, then extended-confirm cells. A dry run takes the first one; RECAL_CELLS picks another."""
    return RETUNE.get(dataset, []) + EXTENDED.get(dataset, [])


def jobs(dataset, cell, budget, threads):
    return []


def is_extended(dataset, cell, budget):
    return (cell, budget) in EXTENDED.get(dataset, [])


def changed_timed(c, d, old_final, new_final, out_suffix=""):
    """Timed rerun of the new final setting, only when it differs from the old result."""
    env = bs.qv_env(10, bs.QV_TIMED_CPUSET)
    return (f"{env} {common.PY} {HERE}/changed_timed.py --cell {c} --old {old_final} --new {new_final} --dir {d} "
            f"--final simulations/approximate_hits/qv_det_final.py --prefix _q{bs.qv_prefix()} --tol {bs.QV_TOL:g} --out-suffix '{out_suffix}'")


def retune_steps(dataset, cell, budget):
    key = f"{cell}_b{budget:g}"
    c = f"{cell}:{budget:g}"
    d = bs.qv_cell_dir(cell, budget)
    env = bs.qv_env(10, bs.QV_TUNE_CPUSET)
    charged = f"{env} QV_CHARGE_REGIONS=1"
    grid = json.dumps(bs.qv_grid()[:2] if common.DRY else bs.qv_grid())
    w = P04.workers(dataset)
    cell_marker = bs.qv_cell_marker(cell, budget)
    counts = d / "region_counts.json"
    tuned = bs.tuned_path("qvcache", cell, budget)
    until = " --until-floor" if ALL_UNTIL_FLOOR or (cell, budget) in UNTIL_FLOOR else ""
    with untagged():
        old_final = bs.qv_cell_dir(cell, budget) / "final.json"
    return [
        P04.post_build(),
        (f"{key}_cell", f"{SETTINGS} qv-cell {cell} {budget:g} 10 && touch {cell_marker}", cell_marker, []),
        (f"{key}_regions", f"{env} {SIM}/qv_region_counts.py {c} --workers {w}", str(counts), [str(counts)]),
        (f"{key}_tune", f"{charged} QV_GRID_JSON='{grid}' {SIM}/qv_det_tune.py {c} --workers {w} --max-queries {bs.qv_prefix()} "
         f"&& touch {d}/runs/TUNED", str(d / "runs" / "TUNED"), []),
        (f"{key}_refine", f"{charged} {SIM}/qv_det_refine.py {c} --workers {w} --target {bs.T0 - bs.QV_TOL:g} && touch {d}/runs/REFINED",
         str(d / "runs" / "REFINED"), []),
        (f"{key}_final", f"{charged} {SIM}/qv_det_final.py {c} --workers {w}{until}{P04.final_args(bs.T0)}",
         str(d / "final.json"), [str(d / "final.json")]),
        (f"{key}_tuned", f"{SETTINGS} tuned-qv {cell} {budget:g} {bs.T0:g} 10", str(tuned), [str(tuned)]),
        (f"{key}_timed", f"{changed_timed(c, d, old_final, d / 'final.json')} && touch {d}/TIMED", f"{d}/TIMED", []),
    ]


def extended_steps(dataset, cell, budget):
    """Read-only candidate list, then (not in a dry run) the confirm in prefix order and the timed rerun if the result changed."""
    key = f"{cell}_b{budget:g}"
    c = f"{cell}:{budget:g}"
    w = P04.workers(dataset)
    with untagged():
        d = bs.qv_cell_dir(cell, budget)
        env = bs.qv_env(10, bs.QV_TUNE_CPUSET)
        final_args = P04.final_args(bs.T0)
        timed = changed_timed(c, d, d / "final.json", d / f"final{SUFFIX}.json", SUFFIX)
    listing = common.RUNS / RUN / dataset / f"{key}_extlist" / "ext_candidates.json"
    steps = [(f"{key}_extlist", f"{env} {SIM}/qv_det_final.py {c} --list-out {listing}{final_args}", str(listing), [str(listing)])]
    if common.DRY:
        return steps
    steps.append((f"{key}_extconfirm", f"{env} {SIM}/qv_det_final.py {c} --workers {w} --until-floor --out-suffix {SUFFIX}{final_args}",
                  str(d / f"final{SUFFIX}.json"), [str(d / f"final{SUFFIX}.json")]))
    steps.append((f"{key}_ext_timed", f"{timed} && touch {d}/TIMED{SUFFIX}", f"{d}/TIMED{SUFFIX}", []))
    return steps


def post(dataset, cell, budget, threads):
    if is_extended(dataset, cell, budget):
        return extended_steps(dataset, cell, budget)
    return retune_steps(dataset, cell, budget)


def expected(dataset, cell, budget):
    if is_extended(dataset, cell, budget):
        with untagged():
            return [str(bs.qv_cell_dir(cell, budget) / f"final{SUFFIX}.json")]
    d = bs.qv_cell_dir(cell, budget)
    return [str(d / "final.json"), str(d / "region_counts.json"), str(bs.tuned_path("qvcache", cell, budget))]
