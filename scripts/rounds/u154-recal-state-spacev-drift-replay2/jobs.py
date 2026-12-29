"""u154-recal-state-spacev-drift-replay2: SPACEV Zipf 0.6 drift throughput replay with ReCal timed in the same round.

p99zzs2-v6-spacev-drift-replay's two ReCal drift runs (debt, none; seed 0; timed) with the budget of u144 (1% minus the largest
complete state of the source run plus a 5% margin), then its replay step: DiskANN alone (none), both ReCal arms, Aker,
Proximity+ and QVCache in one invocation. Aker, Proximity+ and QVCache recordings are the earlier ones. Timed: serial on an idle
instance."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import state_rerun as sr
import v6rounds

RUN = "u154-recal-state-spacev-drift-replay2"
STOP_ON_FAILURE = True
OLD = "p99zzs2-v6-spacev-drift-replay"
SOURCES = (OLD,)
STATE_BYTES = 2_236_348
GROWTH = 0.05
GROUPS = ("spacev-aker-0.6_drift_debt_timed", "spacev-aker-0.6_drift_none_timed")
STATE = {g: STATE_BYTES for g in GROUPS}


def _load():
    path = Path(__file__).parent.parent / OLD / "jobs.py"
    spec = importlib.util.spec_from_file_location("p99zzs2_u154", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SRC = _load()
P12 = SRC.P12
globals().update(v6rounds.derive("p12-drift", RUN, patch=SRC.read_final_aker))
_post = post
cells = cells


def jobs(dataset, cell, budget, threads):
    return []


def _replay_name(cell):
    return f"{cell}_replay{P12.SUFFIX}"


def _report(dataset, cell, budget):
    out = common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_report" / "report.json"
    cmd = (f"{common.PY} scripts/rounds/state_rerun_report.py {RUN} --dataset {dataset} --cell {cell} "
           f"--budget {budget:g} --out {out}")
    return (f"{cell}_b{budget:g}_report", cmd, str(out), [])


def run_names(cell, dataset):
    return [P12.timed_name(cell, f"drift_{v}", dataset) for v in P12.VARIANTS]


def meta(dataset, cell, budget):
    return [(n, budget, STATE_BYTES * (1 + GROWTH)) for n in run_names(cell, dataset)]


def post(dataset, cell, budget, threads):
    new_qv = common.RUNS / RUN / dataset / P12.qv_name(cell, dataset) / "runs" / "qv.json"
    runs, replay = [], []
    for name, cmd, marker, rest in _post(dataset, cell, budget, threads):
        if name in run_names(cell, dataset):
            value = sr.reduced_budget(sr.command_budget(cmd), STATE_BYTES, GROWTH, dataset)
            runs.append((name, sr.rewrite_command(cmd, value, common.RUNS / RUN / dataset / name), marker, rest))
        elif name == _replay_name(cell):
            replay.append((name, cmd.replace(str(new_qv), str(SRC._old_qv(dataset, cell))), marker, rest))
    if len(runs) != len(P12.VARIANTS) or len(replay) != 1:
        raise SystemExit(f"expected {len(P12.VARIANTS)} ReCal runs and one replay step, got {len(runs)} and {len(replay)}")
    return runs + [_report(dataset, cell, budget)] + replay


def expected(dataset, cell, budget):
    files = [f"{n}/{f}" for n in run_names(cell, dataset) for f in ("ogreedy.json", "DONE")]
    return files + [f"{cell}_b{budget:g}_report/report.json", f"{_replay_name(cell)}/replay.json", f"{_replay_name(cell)}/DONE"]
