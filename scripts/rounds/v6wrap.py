"""Final-v6 reruns: load an existing round's jobs.py with common patched so every run uses preset final-v6 and the rule's R and
max_ball_k (R = min(250, L); the exact backend keeps R = 100, max_ball_k = 50). The patch applies to the whole process, which runs
one round."""
import importlib.util
from pathlib import Path

import common

HERE = Path(__file__).parent
_BASE_SETS = common.base_sets
_RUN_COMMAND = common.run_command


def _base_sets(cell, budget, out, *args, deep=None, **kw):
    if deep is None:
        deep = common.deep_for(cell, "diskann" if kw.get("labels", True) else "exact")
    return _BASE_SETS(cell, budget, out, *args, deep=deep, **kw)


def to_v6(sets):
    return [f"preset={common.PRESET_V6}" if s == f"preset={common.PRESET}" else s for s in sets]


def _run_command(sets):
    return _RUN_COMMAND(to_v6(sets))


def _jobs_v6(jobs):
    def wrapped(*args):
        return [(name, to_v6(sets), *rest) for name, sets, *rest in jobs(*args)]
    return wrapped


def restore():
    """Undo the patch (tests)."""
    common.base_sets, common.run_command = _BASE_SETS, _RUN_COMMAND


def load(rnd, new_run):
    """The jobs module of round rnd, writing under the round name new_run."""
    common.base_sets, common.run_command = _base_sets, _run_command
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_") + "_v6", HERE / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUN = new_run
    mod.jobs = _jobs_v6(mod.jobs)
    return mod


def export(mod, namespace):
    """Make a thin jobs.py expose the loaded module's public names."""
    for name in dir(mod):
        if not name.startswith("__"):
            namespace[name] = getattr(mod, name)
