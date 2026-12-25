"""Final-v6 reruns of the SPACEV Zipf 0.6 ReCal arms: an existing round's jobs under the final-v6 preset, with R and max_ball_k
from the deep-list rule and the labels of p93-spacev-r128-labels. Other cells and every non-DiskANN run keep their settings."""
import contextlib
import importlib.util
import types
from pathlib import Path

import common

ROUNDS = Path(__file__).parent
CELL = "spacev-aker-0.6"


def load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_") + "_v6", ROUNDS / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def labels_file(cell):
    """Dry runs read the trimmed labels of the dry label build."""
    return f"{common.RES}/backends/{cell}-r128" + ("-dry" if common.DRY else "") + "/diskann.npz"


def to_v6(sets, cell):
    """sets of an existing job under the v6 preset. The legacy pair R = 100, max_ball_k = 50 of a DiskANN-label run becomes the
    rule's pair and its labels; options an arm appends later (ablations, sweeps) still override."""
    out = list(sets)
    for i, s in enumerate(out):
        if s == f"preset={common.PRESET}":
            out[i] = f"preset={common.PRESET_V6}"
            break
    else:
        if not any(s.startswith("preset=") for s in out):
            out.insert(0, f"preset={common.PRESET_V6}")
    if cell == CELL and "R=100" in out and "max_ball_k=50" in out:
        r, cap = common.deep_for(cell)
        if (r, cap) != (100, 50):
            out[out.index("R=100")] = f"R={r}"
            out[out.index("max_ball_k=50")] = f"max_ball_k={cap}"
            for i, s in enumerate(out):
                if s.startswith("backend_file="):
                    out[i] = f"backend_file={labels_file(cell)}"
                    break
    return out


@contextlib.contextmanager
def v6_commands():
    """Commands built through common.run_command inside the block (post steps of the drift rounds) use the v6 settings."""
    orig = common.run_command

    def run_command(sets):
        cell = next((s.split("/online/")[-1] for s in sets if s.startswith("prep=")), None)
        return orig(to_v6(sets, cell))

    common.run_command = run_command
    try:
        yield
    finally:
        common.run_command = orig


def derive(src, run, keep=None, patch=None):
    """Attributes of a round module that runs the jobs of round src under the v6 preset, results under run.
    keep(cell, budget) -> bool selects the cells (default: the SPACEV Zipf 0.6 cell); patch(mod) edits the loaded module."""
    mod = load(src)
    old = mod.RUN
    for name in dir(mod):
        obj = getattr(mod, name)
        if isinstance(obj, types.ModuleType) and getattr(obj, "RUN", None) == old:
            obj.RUN = run
    mod.RUN = run
    if patch is not None:
        patch(mod)
    keep = keep or (lambda cell, budget: cell == CELL)

    def cells(dataset):
        return [(c, b) for c, b in mod.cells(dataset) if keep(c, b)]

    def jobs(dataset, cell, budget, threads):
        return [(name, to_v6(sets, cell)) for name, sets in mod.jobs(dataset, cell, budget, threads)]

    def post(dataset, cell, budget, threads):
        with v6_commands():
            return mod.post(dataset, cell, budget, threads)

    attrs = {"RUN": run, "cells": cells, "jobs": jobs, "expected": mod.expected}
    if hasattr(mod, "post"):
        attrs["post"] = post
    return attrs
