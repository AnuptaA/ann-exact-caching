"""u159-qvcache-retime-medrag: QVCache at MedRAG 0.1% re-timed at the kept setting, DiskANN alone timed in the same session.

The setting is the one in qvcache_det_diskann (hit 0.0115, kept on Dec 26), not the later pbcc2 retune that u157 picked.
Steps: DiskANN alone, QVCache timed at the kept setting, a two-arm throughput replay (none, QVCache), summary."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import timed_session as ts

RUN = "u159-qvcache-retime-medrag"
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
CELL = "medrag-ip-100k"
BUDGET = 0.001
SOURCE_RES = "qvcache_det_diskann"


def _load_p9zza():
    path = Path(__file__).parent.parent / "p9zza-latency-v6" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p9zza_u159", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._M.RUN = RUN
    return mod


P01 = _load_p9zza()._M


def cells(dataset):
    return [(CELL, BUDGET)] if dataset == "medrag" else []


def jobs(dataset, cell, budget, threads):
    return []


def summary_step(dataset):
    root = P01.root(dataset)
    out = root / f"{CELL}_summary" / "summary.json"
    cmd = f"{common.PY} {HERE}/summary.py {root} {CELL} {BUDGET:g} {out}"
    return (f"{CELL}_summary", cmd, str(out), [])


def post(dataset, cell, budget, threads):
    root = P01.root(dataset)
    steps = [P01.point_step(dataset, f"{CELL}_base_ref", CELL, None)]
    steps.append(ts.qv_step(common.PY, root, CELL, BUDGET, "u159", SOURCE_RES))
    arms = ["none", f"qvcache@{BUDGET:g}={ts.qv_out(root, CELL, BUDGET)}"]
    name, cmd, out, _ = P01.replay_step(dataset, f"{CELL}_replay", CELL, arms)
    steps.append(ts.replay_step(common.PY, cmd, name, out))
    steps.append(summary_step(dataset))
    return steps


def expected(dataset, cell, budget):
    return [f"{CELL}_base_ref/{f}" for f in ("throughput.json", "DONE")] + [
        f"{CELL}_b{BUDGET:g}_qvcache_timed/timed.json", f"{CELL}_replay/replay.json", f"{CELL}_summary/summary.json"]
