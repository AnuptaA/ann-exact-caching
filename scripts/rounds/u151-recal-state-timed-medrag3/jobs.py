"""u151-recal-state-timed-medrag3: MedRAG 0.03% and 0.1% with every method timed in one session.

DiskANN alone, the equal-memory node cache, ReCal at the reduced budgets, Aker and Proximity+ run on the same machine state; then
QVCache at 0.1% (0.03% has no setting that meets the target) and the 0.1% throughput replay of every arm. Misses of ReCal are
charged this session's DiskANN deep-query latency; the baselines are composed in timed_session.py with this session's
DiskANN-alone mean. The QVCache re-time and the replay are last so that their failure keeps the other results."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import timed_session as ts

RUN = "u151-recal-state-timed-medrag3"
FIRST = "u133-recal-state-timed-medrag"
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
CELL = "medrag-ip-100k"
# tune budget -> reduced budget (u098 medrag cells)
BUDGETS = {0.0003: 0.000254754, 0.001: 0.000938021}
REPLAY_BUDGET = 0.001
QV_BUDGETS = (0.001,)


def _load_p9zza():
    path = Path(__file__).parent.parent / "p9zza-latency-v6" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p9zza_u151", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._M.RUN = RUN
    return mod


SRC = _load_p9zza()
P01 = SRC._M


def cells(dataset):
    return [(CELL, REPLAY_BUDGET)] if dataset == "medrag" else []


def jobs(dataset, cell, budget, threads):
    return []


def summary_step(dataset, name):
    root = P01.root(dataset)
    out = root / name / "summary.json"
    tunes = " ".join(f"{b:g}" for b in BUDGETS)
    cmd = f"{common.PY} scripts/rounds/timed_session.py {root} {CELL} {CELL}_base_ref {out} {tunes}"
    return (name, cmd, str(out), [])


def post(dataset, cell, budget, threads):
    steps = []
    root = P01.root(dataset)
    check = P01.check_path(dataset, CELL)
    if common.DRY:
        args = ["check", "--cell", CELL, "--out", check, "--budget-list", *[f"{b:g}" for b in BUDGETS]]
        steps += [(f"{CELL}_nodes_check", P01.drv(*args), str(check), []), P01.point_step(dataset, f"{CELL}_base", CELL, None)]
    old = (root if common.DRY else common.RUNS / FIRST / dataset) / (f"{CELL}_base" if common.DRY else f"{CELL}_base_ref")
    steps.append(P01.point_step(dataset, f"{CELL}_base_ref", CELL, None))
    new = root / f"{CELL}_base_ref"
    report = root / f"{CELL}_reference" / "reference.json"
    steps.append((f"{CELL}_reference", f"{common.PY} {HERE}/reference.py {old} {new} {report}", str(report), []))
    for tune in BUDGETS:
        steps.append(P01.point_step(dataset, f"{CELL}_b{tune:g}_node", CELL, tune, 0.0))
    for tune, reduced in BUDGETS.items():
        steps.append(SRC.ours_step(dataset, f"{CELL}_b{tune:g}_ours", CELL, reduced, new / P01.DEEP_LAT, threads, tune))
    for tune in BUDGETS:
        steps += [ts.aker_step(common.PY, root, CELL, tune, mode) for mode in ("aker", "prox")]
    steps.append(summary_step(dataset, f"{CELL}_summary_core"))
    for tune in QV_BUDGETS:
        steps.append(ts.qv_step(common.PY, root, CELL, tune, "u151"))
    b = REPLAY_BUDGET
    arms = ["none", f"ours@{b:g}={root / f'{CELL}_b{b:g}_ours' / 'ogreedy.json'}",
            f"aker@{b:g}={ts.aker_out(root, CELL, b, 'aker') / 'aker.json'}",
            f"proximity@{b:g}={ts.aker_out(root, CELL, b, 'prox') / 'aker.json'}",
            f"qvcache@{b:g}={ts.qv_out(root, CELL, b)}"]
    name, cmd, out, _ = P01.replay_step(dataset, f"{CELL}_replay_all", CELL, arms, node_budgets=[b])
    steps.append(ts.replay_step(common.PY, cmd, name, out))
    steps.append(summary_step(dataset, f"{CELL}_summary"))
    return steps


def expected(dataset, cell, budget):
    files = [f"{CELL}_base_ref/{f}" for f in ("throughput.json", "DONE")] + [f"{CELL}_reference/reference.json"]
    for tune in BUDGETS:
        files += [f"{cell}_b{tune:g}_node/{f}" for f in P01.POINT_FILES]
        files += [f"{cell}_b{tune:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
        files += [f"{cell}_b{tune:g}_{m}_timed/out/aker.json" for m in ("aker", "prox")]
    files += [f"{cell}_b{tune:g}_qvcache_timed/timed.json" for tune in QV_BUDGETS]
    return files + [f"{CELL}_summary_core/summary.json", f"{CELL}_replay_all/replay.json", f"{CELL}_replay_all/DONE",
                    f"{CELL}_summary/summary.json"]
