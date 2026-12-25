"""R and max_ball_k of the intruder-count rounds (pc1 to pc3): the headline rule of each cell, not the fixed pair of r11 to r13."""
import common
import v6rounds


def drop_last(sets, option):
    if option in sets:
        del sets[len(sets) - 1 - sets[::-1].index(option)]


def rule_command(run_command):
    def command(sets):
        sets = list(sets)
        for option in ("R=100", "max_ball_k=50"):
            drop_last(sets, option)
        cell = next((s.split("/online/")[-1] for s in sets if s.startswith("prep=")), None)
        return run_command(v6rounds.to_v6(sets, cell))

    return command


def apply():
    """Call after v6wrap.load: later run_command calls of the round use the rule."""
    common.run_command = rule_command(common.run_command)
