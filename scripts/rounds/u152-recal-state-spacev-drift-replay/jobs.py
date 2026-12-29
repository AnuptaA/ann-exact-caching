"""u152-recal-state-spacev-drift-replay: the closed-loop throughput replay of SPACEV Zipf 0.6 drift with ReCal's u144 recordings.

p99zzs2-v6-spacev-drift-replay's replay step, unchanged except that the two ReCal arms (debt, none) read the seed-0 four-phase
runs of u144. DiskANN alone (none), the two ReCal arms, Aker, Proximity+ and QVCache replay in one invocation, so they share one
backend session. Timed: serial on an idle instance."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import v6rounds

RUN = "u152-recal-state-spacev-drift-replay"
STOP_ON_FAILURE = True
OLD = "p99zzs2-v6-spacev-drift-replay"
SOURCE = "u144-recal-state-spacev-drift3"


def _load():
    path = Path(__file__).parent.parent / OLD / "jobs.py"
    spec = importlib.util.spec_from_file_location("p99zzs2_u152", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SRC = _load()
P12 = SRC.P12
globals().update(v6rounds.derive("p12-drift", RUN, patch=SRC.read_final_aker))
_post = post
_expected = expected


def jobs(dataset, cell, budget, threads):
    return []


def _swap(command, dataset, cell):
    for variant in P12.VARIANTS:
        name = P12.timed_name(cell, f"drift_{variant}", dataset)
        old = common.RUNS / RUN / dataset / name / "ogreedy.json"
        new = common.RUNS / SOURCE / dataset / name / "ogreedy.json"
        command = command.replace(str(old), str(new))
    new_qv = common.RUNS / RUN / dataset / P12.qv_name(cell, dataset) / "runs" / "qv.json"
    return command.replace(str(new_qv), str(SRC._old_qv(dataset, cell)))


def post(dataset, cell, budget, threads):
    replay = f"{cell}_replay{P12.SUFFIX}"
    steps = [(name, _swap(cmd, dataset, cell), marker, rest)
             for name, cmd, marker, rest in _post(dataset, cell, budget, threads) if name == replay]
    if len(steps) != 1:
        raise SystemExit(f"expected one replay step {replay}, found {len(steps)}")
    return steps


def expected(dataset, cell, budget):
    replay = f"{cell}_replay{P12.SUFFIX}"
    return [f"{replay}/replay.json", f"{replay}/DONE"]
