"""u150-recal-state-timed-laion3: LAION 0.3% with every method timed in one session.

DiskANN alone, the equal-memory node cache, ReCal at the reduced budget, Aker, Proximity+ and QVCache run one after the other
on the same machine state. Misses of ReCal are charged this session's DiskANN deep-query latency; the baselines are composed in
summary.py with this session's DiskANN-alone mean. The QVCache re-time is last so that its failure keeps the other results."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import timed_session as ts

RUN = "u150-recal-state-timed-laion3"
FIRST = "u125-recal-state-timed-laion"
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
CELL = "rc-diffusiondb"
TUNE_BUDGET = 0.003
REDUCED_BUDGET = 0.002779721


def _load_pa8():
    path = Path(__file__).parent.parent / "pa8-v6-latency" / "jobs.py"
    spec = importlib.util.spec_from_file_location("pa8_u150", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.P01.RUN = RUN
    return mod


PA8 = _load_pa8()
P01 = PA8.P01


def cells(dataset):
    return [(CELL, TUNE_BUDGET)] if dataset == "laion" else []


def jobs(dataset, cell, budget, threads):
    return []


def point(dataset, name, budget=None):
    out = P01.root(dataset) / name
    args = ["point", "--cell", CELL, "--out", out, "--check", PA8.check_path(dataset, CELL)]
    if budget is not None:
        args += ["--budget", f"{budget:g}", "--phi", "0.0"]
    return (name, P01.drv(*args), str(out / "throughput.json"), [])


def summary_step(dataset, name):
    root = P01.root(dataset)
    out = root / name / "summary.json"
    cmd = f"{common.PY} scripts/rounds/timed_session.py {root} {CELL} {CELL}_base_ref {out} {TUNE_BUDGET:g}"
    return (name, cmd, str(out), [])


def post(dataset, cell, budget, threads):
    steps = []
    root = P01.root(dataset)
    if common.DRY:
        steps += [P01.check_step(dataset, CELL), point(dataset, f"{CELL}_base")]
    old = (root if common.DRY else common.RUNS / FIRST / dataset) / (f"{CELL}_base" if common.DRY else f"{CELL}_base_ref")
    steps.append(point(dataset, f"{CELL}_base_ref"))
    new = root / f"{CELL}_base_ref"
    report = root / f"{CELL}_reference" / "reference.json"
    steps.append((f"{CELL}_reference", f"{common.PY} {HERE}/reference.py {old} {new} {report}", str(report), []))
    steps.append(point(dataset, f"{CELL}_b{budget:g}_node", budget))
    steps.append(PA8.ours_step(dataset, f"{CELL}_b{budget:g}_ours", CELL, REDUCED_BUDGET, new / P01.DEEP_LAT, threads, budget))
    steps += [ts.aker_step(common.PY, root, CELL, budget, mode) for mode in ("aker", "prox")]
    steps.append(summary_step(dataset, f"{CELL}_summary_core"))
    steps.append(ts.qv_step(common.PY, root, CELL, budget, "u150"))
    steps.append(summary_step(dataset, f"{CELL}_summary"))
    return steps


def expected(dataset, cell, budget):
    return ([f"{CELL}_base_ref/{f}" for f in ("throughput.json", "DONE")] + [f"{CELL}_reference/reference.json"]
            + [f"{cell}_b{budget:g}_node/{f}" for f in P01.POINT_FILES]
            + [f"{cell}_b{budget:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
            + [f"{cell}_b{budget:g}_{m}_timed/out/aker.json" for m in ("aker", "prox")]
            + [f"{cell}_b{budget:g}_qvcache_timed/timed.json", f"{CELL}_summary_core/summary.json", f"{CELL}_summary/summary.json"])
