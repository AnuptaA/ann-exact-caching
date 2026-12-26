"""pbc9b-qvcache-retune: the QVCache baseline retuned with every prefix run charged like its full-stream run.

Per cell: cell file, full-stream region counts per (dims, buckets) pair (qv_region_counts.py), stage 1 and the refinement on the
40k prefix with each setting's own capacity (QV_CHARGE_REGIONS=1: PCA dimension and region count of the setting), the full-stream runs
in order of prefix hit rate until one meets the floor (qv_det_final.py --until-floor), the tuned file and the timed rerun.
Everything is written under tagged folders (RECAL_AKER_TAG, set by the instance script), so earlier results are not touched.
T 0.9, K 10 only. The cell lists below are the cells of the instance scripts' RECAL_CELLS."""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "pbc9b-qvcache-retune"
SIM = f"{common.PY} simulations/approximate_hits"
SETTINGS = f"{common.PY} scripts/rounds/baseline_settings.py"
# headline cells with no meeting setting or a large charge mismatch first
CELLS = {
    "spacev": [("spacev-aker-0.99", 0.03), ("spacev-aker-0.6", 0.03), ("spacev-aker-0.6", 0.1), ("spacev-aker-0.99", 0.1),
               ("spacev-aker-0.6", 0.01), ("spacev-aker-0.99", 0.01), ("spacev-aker-0.6", 0.003), ("spacev-aker-0.99", 0.003)],
    "laion": [("rc-diffusiondb", 0.03), ("rc-diffusiondb", 0.01), ("rc-diffusiondb", 0.003)],
    "medrag": [("medrag-ip-100k", 0.0003), ("medrag-ip-100k", 0.001), ("medrag-ip-100k", 0.003)],
    "triviaqa": [("triviaqa-ip-0.99", 0.03), ("triviaqa-ip-0.99", 0.003), ("triviaqa-ip-0.99", 0.01), ("triviaqa-ip-0.6", 0.003)],
}


def _p04():
    spec = importlib.util.spec_from_file_location("p04_jobs", Path(__file__).parent.parent / "p04-qvcache" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P04 = _p04()


def cells(dataset):
    return CELLS.get(dataset, [])


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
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
    return [
        P04.post_build(),
        (f"{key}_cell", f"{SETTINGS} qv-cell {cell} {budget:g} 10 && touch {cell_marker}", cell_marker, []),
        (f"{key}_regions", f"{env} {SIM}/qv_region_counts.py {c} --workers {w}", str(counts), [str(counts)]),
        (f"{key}_tune", f"{charged} QV_GRID_JSON='{grid}' {SIM}/qv_det_tune.py {c} --workers {w} --max-queries {bs.qv_prefix()} "
         f"&& touch {d}/runs/TUNED", str(d / "runs" / "TUNED"), []),
        (f"{key}_refine", f"{charged} {SIM}/qv_det_refine.py {c} --workers {w} --target {bs.T0 - bs.QV_TOL:g} && touch {d}/runs/REFINED",
         str(d / "runs" / "REFINED"), []),
        (f"{key}_final", f"{charged} {SIM}/qv_det_final.py {c} --workers {w} --until-floor{P04.final_args(bs.T0)}",
         str(d / "final.json"), [str(d / "final.json")]),
        (f"{key}_tuned", f"{SETTINGS} tuned-qv {cell} {budget:g} {bs.T0:g} 10", str(tuned), [str(tuned)]),
        (f"{key}_timed", f"{bs.qv_env(10, bs.QV_TIMED_CPUSET)} {SIM}/qv_det_final.py {c} --workers 1 --timed{P04.final_args(bs.T0)} "
         f"&& touch {d}/TIMED", f"{d}/TIMED", []),
    ]


def expected(dataset, cell, budget):
    d = bs.qv_cell_dir(cell, budget)
    return [str(d / "final.json"), str(d / "region_counts.json"), str(bs.tuned_path("qvcache", cell, budget))]
