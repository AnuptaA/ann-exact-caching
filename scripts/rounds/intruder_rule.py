"""R, max_ball_k and labels of the intruder-count and linear-model rounds: the headline's, per cell.

Headline sources: SPACEV Zipf 0.6 runs R = 128 on the r128 labels (v6rounds), LAION R = 250 on the r250 labels (laion_v6); the other
cells use the stored labels with the deep rule's R and max_ball_k."""
import common
import laion_v6
import v6rounds


def drop_last(sets, option):
    if option in sets:
        del sets[len(sets) - 1 - sets[::-1].index(option)]


def option_value(sets, key):
    hits = [s.split("=", 1)[1] for s in sets if s.startswith(key + "=")]
    return hits[-1] if hits else None


def set_backend_file(sets, path):
    return [f"backend_file={path}" if s.startswith("backend_file=") else s for s in sets]


def headline_labels(sets, cell):
    """sets with the answer-list file of the cell's headline round (only DiskANN-label runs have one)."""
    sets = list(sets)
    r = option_value(sets, "R")
    if r is None or option_value(sets, "backend_file") is None:
        return sets
    if cell == v6rounds.CELL and int(r) == 128:
        return set_backend_file(sets, v6rounds.labels_file(cell))
    depth = laion_v6.DEEP_LABELS.get(cell)
    if depth is not None and int(r) <= depth:
        return set_backend_file(sets, f"{common.RES}/backends/{cell}-r{depth}/diskann.npz")
    return sets


def rule_command(run_command):
    def command(sets):
        sets = list(sets)
        for option in ("R=100", "max_ball_k=50"):
            drop_last(sets, option)
        cell = next((s.split("/online/")[-1] for s in sets if s.startswith("prep=")), None)
        return run_command(headline_labels(v6rounds.to_v6(sets, cell), cell))

    return command


def apply():
    """Call after v6wrap.load: later run_command calls of the round use the rule."""
    common.run_command = rule_command(common.run_command)
