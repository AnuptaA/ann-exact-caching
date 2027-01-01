"""u251m-v14-timed-medrag-ruleb-shares: ReCal timed at MedRAG 0.1% memory shares 1/4, 1/2 and 3/4, budgets by rule B.

Rule B: worst-case batch state (per-part maxima of the u209 run at the share plus a full batch of vectors), floored to whole
vectors, times 1.10, taken out of the share budget. Steps run one at a time between two DiskANN-alone anchors; reference
means are recorded, not enforced."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import rerun_v14 as rv

RUN = "u251m-v14-timed-medrag-ruleb-shares"
STOP_ON_FAILURE = False
CELL = "medrag-ip-100k"
TUNE = 0.001
BUDGETS = {0.25: "0.000180838", 0.5: "0.000434015", 0.75: "0.000685397"}
DRIVER = "scripts/rounds/p01e-latency/driver.py"
REFERENCE = "scripts/rounds/reference_v14.py"


def _load_p01e():
    path = Path(__file__).parent.parent / "p01e-latency" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p01e_u251m", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUN = RUN
    return mod


P01 = _load_p01e()


def entries():
    return [dict(rv.SPEC[f"{CELL}_b{TUNE:g}_phi{phi:g}_ours|p9zza-latency-v6"], new_budget=b) for phi, b in BUDGETS.items()]


def cells(dataset):
    return [(CELL, TUNE)] if dataset == "medrag" else []


def jobs(dataset, cell, budget, threads):
    return []


def _reference(dataset, tag):
    root = P01.root(dataset)
    old = root / f"{CELL}_base_old"
    new = root / f"{CELL}_base_ref_{tag}"
    report = root / f"{CELL}_reference_{tag}" / "reference.json"
    return (f"{CELL}_reference_{tag}", f"{common.PY} {REFERENCE} {old} {new} {report} record", str(report), [])


def post(dataset, cell, budget, threads):
    root = P01.root(dataset)
    check = P01.check_path(dataset, CELL)
    p01e = common.RUNS / "p01e-latency" / dataset / f"{CELL}_nodes_check" / "nodes_check.json"
    fetch = (f"mkdir -p {check.parent}; cp {p01e} {check}; mkdir -p {root / f'{CELL}_base_old'}; "
             f"cp {common.RUNS / 'p01e-latency' / dataset / f'{CELL}_base' / 'backend_s50.json'} {root / f'{CELL}_base_old'}/")
    steps = [(f"{CELL}_nodes_check", f"bash -c '{fetch}'", str(check), [])]
    steps.append(P01.point_step(dataset, f"{CELL}_base_ref_start", CELL, None))
    steps.append(_reference(dataset, "start"))
    for entry in entries():
        steps.append(rv.step_of(RUN, entry))
    steps.append(P01.point_step(dataset, f"{CELL}_base_ref_end", CELL, None))
    steps.append(_reference(dataset, "end"))
    return steps


def expected(dataset, cell, budget):
    files = [f"{CELL}_nodes_check/nodes_check.json"]
    for tag in ("start", "end"):
        files += [f"{CELL}_base_ref_{tag}/throughput.json", f"{CELL}_reference_{tag}/reference.json"]
    return files + [f"{e['job']}/ogreedy.json" for e in entries()]
