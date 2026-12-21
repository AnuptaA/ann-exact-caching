"""f08c-scale-aker: Aker and Proximity+ on the scaling prefixes (Phase 8): tuned per prefix and cache size at T = 0.9 with the same
tuner and selection rule as f07-aker (exact top-500 labels, as jd's Fig. 23); no timed runs. Needs the preps of f08a-scale-prep and
the Aker build of f07-aker (rebuilt here when missing). Tuned settings: baseline_settings.tuned_path("aker", cell, budget)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "f08c-scale-aker"
BUILD_MARKER = "simulations/approximate_hits/aker_real/aker_filter_ef.built"
SETTINGS = f"{common.PY} scripts/rounds/baseline_settings.py"


def cells(dataset):
    return bs.scale_cells() if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    marker = f"{bs.aker_tune_dir(10)}/{cell}/trace_b{budget:g}/TUNED_T0.9"
    tuned = bs.tuned_path("aker", cell, budget)
    return [("build_aker", "bash scripts/rounds/baseline_build_aker.sh", BUILD_MARKER, []),
            (f"{cell}_b{budget:g}_tune", f"{bs.aker_tune_cmd(cell, budget)} && touch {marker}", marker, []),
            (f"{cell}_b{budget:g}_select", f"{SETTINGS} select-aker {cell} {budget:g} 0.9 10", str(tuned), [str(tuned)])]


def expected(dataset, cell, budget):
    return [str(bs.tuned_path("aker", cell, budget))]
