"""Final-v6 variants of existing rounds: the same jobs with preset=final-v6, and R, max_ball_k and the labels of the deep rule.

A rerun round loads the original round's jobs.py, sets its RUN to the new round name and converts every job with convert()."""
import importlib.util
from pathlib import Path

import common

# Deep answer lists beyond the stored 100 and 500 (p73-r250-labels); the real folder also serves dry runs.
DEEP_LABELS = {"rc-diffusiondb": 250}


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_") + "_v6", Path(__file__).parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _replace_first(sets, key, value):
    for i, item in enumerate(sets):
        if item.startswith(key + "="):
            sets[i] = f"{key}={value}"
            return
    sets.append(f"{key}={value}")


def convert(sets):
    """preset=final -> final-v6 and, for a run with DiskANN labels, R and max_ball_k from the rule (the first R= and
    max_ball_k= of the list, which base_sets wrote; later overrides of an ablation stay). Exact-backend runs keep R = 100."""
    sets = list(sets)
    if sets and sets[0] == "preset=" + common.PRESET:
        sets[0] = "preset=" + common.PRESET_V6
    if not any(s.startswith("backend_file=") for s in sets):
        return sets
    cell = next(s for s in sets if s.startswith("prep=")).rsplit("/", 1)[1]
    R, cap = common.deep_for(cell)
    _replace_first(sets, "R", R)
    _replace_first(sets, "max_ball_k", cap)
    depth = DEEP_LABELS.get(cell)
    if depth is not None and R <= depth:
        _replace_first(sets, "backend_file", f"{common.RES}/backends/{cell}-r{depth}/diskann.npz")
    return sets


def converted_jobs(mod, run):
    def jobs(dataset, cell, budget, threads):
        mod.RUN = run
        return [(name, convert(sets)) for name, sets in mod.jobs(dataset, cell, budget, threads)]
    return jobs
