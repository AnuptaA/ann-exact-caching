"""p99zzsd-v13-ablations099: p10-ablations under final-v6 on SPACEV Zipf 0.99. Untimed. Besides the current bars it keeps the arms
of the earlier p10 run that the current list dropped (mini, noadmit, k20, sq8, sq16), so every old Zipf 0.99 run is rerun."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

CELL = "spacev-aker-0.99"
OLD_ABLATIONS = {
    "mini": ["mini_cache_share=0.02"],
    "noadmit": ["og_admit_all=0"],
    "k20": ["max_ball_k=20"],
}
OLD_SHELL_CODES = {f"sq{b}": ["core_shell_code=sq", f"bits={b}", "f=0.85"] for b in (8, 16)}


def add_old_arms(mod):
    mod.ABLATIONS.update(OLD_ABLATIONS)
    mod.SHELL_CODES.update(OLD_SHELL_CODES)


globals().update(v6rounds.derive("p10-ablations", "p99zzsd-v13-ablations099", keep=lambda cell, budget: cell == CELL, patch=add_old_arms))
