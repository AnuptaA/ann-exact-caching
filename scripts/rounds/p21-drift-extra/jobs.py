"""p21-drift-extra: the drift streams p12-drift does not run, untimed, seed 0, final preset, DiskANN labels, 1% (MedRAG 0.1%).
Per cell: ours none (recalibration only), debt (the final design) and hold, as in p12-drift, on the extra stream: multishift (start
mix, mild shift, full shift, return) where p12-drift runs the abrupt shift, and the abrupt shift where p12-drift runs multishift
(SPACEV). A prep step adds the multishift stream to the cell's prep when it has none. An unservable shift (queries no cache content
can serve) is not defined in the code and is not part of this round. Undecided at the time of writing, so it sorts last.

RECAL_DRIFT_EXTRA_SCOPE selects the datasets: all (default: all four) or one (SPACEV)."""
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p21-drift-extra"
SEED = 0


def _drift():
    spec = importlib.util.spec_from_file_location("p12_drift", Path(__file__).parent.parent / "p12-drift" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P12 = _drift()
VARIANTS = P12.VARIANTS


def scope():
    value = os.environ.get("RECAL_DRIFT_EXTRA_SCOPE", "all")
    if value not in ("all", "one"):
        raise SystemExit(f"RECAL_DRIFT_EXTRA_SCOPE must be all or one, not {value!r}")
    return value


def extra_stream(dataset):
    return "shift" if P12.DRIFT[dataset][2] == "multishift" else "multishift"


def cells(dataset):
    if scope() == "one" and dataset != "spacev":
        return []
    cell, budget, _ = P12.DRIFT[dataset]
    return [(cell, budget)]


def run_name(cell, variant):
    return f"{cell}_{extra_stream_of(cell)}_{variant}_s{SEED}"


def extra_stream_of(cell):
    dataset = next(d for d, (c, _, _) in P12.DRIFT.items() if c == cell)
    return extra_stream(dataset)


def prep_marker(dataset, cell):
    return common.RUNS / RUN / dataset / f"{cell}_prep" / "ok"


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    """The prep step, then the three variants serially (an online_sim run each)."""
    steps = [prep_step(dataset, cell)]
    stream = extra_stream(dataset)
    for variant, extra in VARIANTS.items():
        name = run_name(cell, variant)
        out = common.RUNS / RUN / dataset / name
        sets = common.base_sets(cell, budget, out, None, threads, seed=SEED, variant=P12.VARIANT(dataset))
        steps.append((name, common.run_command(["preset=final"] + sets + [f"stream={stream}"] + extra), str(out / "ogreedy.json"), []))
    return steps


def prep_step(dataset, cell):
    """The prep step: adds the extra stream to the cell's prep when it lacks it (no-op otherwise)."""
    prep = f"{common.RES}/online/{cell}"
    stream = extra_stream(dataset)
    marker = prep_marker(dataset, cell)
    check = f"{common.PY} -c \"import numpy as np,sys; sys.exit(0 if '{stream}' in np.load('{prep}/streams.npz').files else 1)\""
    add = f"PYTHONPATH=. {common.PY} simulations/approximate_hits/online_prepare.py --add-multishift --out {prep}"
    fill = f"{check} || {add}" if stream == "multishift" else check
    return (f"{cell}_prep", f"{fill} && mkdir -p {marker.parent} && touch {marker}", str(marker), [])


def expected(dataset, cell, budget):
    return [f"{run_name(cell, v)}/{f}" for v in VARIANTS for f in ("ogreedy.json", "DONE")]
