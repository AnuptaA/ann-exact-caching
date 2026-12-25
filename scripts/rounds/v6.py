"""final-v6 variants of existing rounds: preset=final-v6 and R, max_ball_k from the rule on the cell's tuned search list
(exact backend runs keep R = 100, max_ball_k = 50). apply() patches common.base_sets and common.run_command for the current process only; a v6 round's
jobs.py calls it before it loads the round it reruns."""
import common


def apply():
    original = common.base_sets
    if getattr(original, "v6", False):
        return

    def base_sets(cell, budget, out, *args, deep=None, **kw):
        if deep is None:
            deep = common.deep_for(cell, "diskann" if kw.get("labels", True) else "exact")
        return original(cell, budget, out, *args, deep=deep, **kw)

    run_command = common.run_command

    def run_command_v6(sets):
        return run_command([f"preset={common.PRESET_V6}" if s == "preset=final" else s for s in sets])

    base_sets.v6 = True
    common.base_sets = base_sets
    common.run_command = run_command_v6


def preset_v6(jobs):
    """jobs(dataset, cell, budget, threads) with every preset=final replaced by preset=final-v6."""
    def wrapped(*args):
        return [(name, [f"preset={common.PRESET_V6}" if s == "preset=final" else s for s in sets]) for name, sets in jobs(*args)]
    return wrapped
