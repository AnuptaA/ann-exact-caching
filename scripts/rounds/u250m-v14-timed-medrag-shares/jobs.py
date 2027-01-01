"""u250m-v14-timed-medrag-shares: MedRAG 0.1% memory shares 1/4, 1/2 and 3/4 in one timed session.

Steps run one at a time: DiskANN alone (start), ReCal at share 3/4 with its budget reduced by rule A (margin 0.10 on its own
state), the node cache at the complement of each share, DiskANN alone (end). Reference means are recorded, not enforced."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import rerun_v14 as rv

RUN = "u250m-v14-timed-medrag-shares"
STOP_ON_FAILURE = False
CELL = "medrag-ip-100k"
TUNE = 0.001
SHARES = (0.25, 0.5, 0.75)
OURS_KEY = f"{CELL}_b0.001_phi0.75_ours|p9zza-latency-v6"
OURS_BUDGET = "0.000711047"
DRIVER = "scripts/rounds/p01e-latency/driver.py"
REFERENCE = "scripts/rounds/reference_v14.py"


def _load_p01e():
    path = Path(__file__).parent.parent / "p01e-latency" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p01e_u250m", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUN = RUN
    return mod


P01 = _load_p01e()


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
    entry = dict(rv.SPEC[OURS_KEY], new_budget=OURS_BUDGET)
    steps.append(rv.step_of(RUN, entry))
    for phi in SHARES:
        steps.append(P01.point_step(dataset, f"{CELL}_b{TUNE:g}_phi{phi:g}_node", CELL, TUNE, phi))
    steps.append(P01.point_step(dataset, f"{CELL}_base_ref_end", CELL, None))
    steps.append(_reference(dataset, "end"))
    return steps


def expected(dataset, cell, budget):
    files = [f"{CELL}_nodes_check/nodes_check.json"]
    for tag in ("start", "end"):
        files += [f"{CELL}_base_ref_{tag}/throughput.json", f"{CELL}_reference_{tag}/reference.json"]
    files.append(f"{entry_job()}/ogreedy.json")
    for phi in SHARES:
        files += [f"{CELL}_b{TUNE:g}_phi{phi:g}_node/{f}" for f in P01.POINT_FILES]
    return files


def entry_job():
    return rv.SPEC[OURS_KEY]["job"]
