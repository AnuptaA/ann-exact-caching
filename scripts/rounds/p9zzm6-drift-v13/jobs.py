"""p9zzm6-drift-v13: ReCal's arms of p12-drift under the final-v6 preset: the stationary oracle lines (jobs) and the two drift variants
(none, debt) on the drift stream. The baselines (Aker, Proximity+, QVCache) and the replay stay as in p12-drift. Untimed (MedRAG).
Same cell, seed 0 and tuned ef1; new round name, existing results untouched."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import v6wrap

RUN = "p9zzm6-drift-v13"
_M = v6wrap.load("p12-drift", RUN)


def post(dataset, cell, budget, threads):
    """The none and debt drift runs, ReCal only."""
    steps = []
    for variant, extra in _M.VARIANTS.items():
        name = _M.timed_name(cell, f"drift_{variant}", dataset)
        out = _M.run_dir(dataset, name)
        sets = _M.base(dataset, cell, budget, name, threads, 0) + ["log_served=True", f"stream={_M.stream_of(cell)}"] + extra
        steps.append((name, common.run_command([f"preset={common.PRESET}"] + sets), str(out / "ogreedy.json"), []))
    return steps


def expected(dataset, cell, budget):
    files = []
    for variant in _M.VARIANTS:
        run = _M.timed_name(cell, f"drift_{variant}", dataset)
        files += [f"{run}/ogreedy.json", f"{run}/DONE"]
    if _M.stream_of(cell) == "shift":
        for phase in ("A", "B"):
            files += [f"{cell}_oracle{phase}_s0/ogreedy.json", f"{cell}_oracle{phase}_s0/DONE"]
    return files


_M.post, _M.expected = post, expected
v6wrap.export(_M, globals())
