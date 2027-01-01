"""u252-v14-timed-triviaqa2-b4: ReCal timed at TriviaQA 0.99 1% memory shares 1/4 and 3/4.

Budget rule of the 1/2 share (u235): share minus 1.05 x the complete state of a run, here the u235 run at share 1/2 as the
state of both shares. The node cache at the complement of each share is timed first: its deep latency is what ReCal's misses are
charged. Steps run one at a time between two DiskANN-alone anchors; reference means are recorded, not enforced."""
import copy
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import rerun_v14 as rv

RUN = "u252-v14-timed-triviaqa2-b4"
STOP_ON_FAILURE = False
DATASET = "triviaqa"
CELL = "triviaqa-ip-0.99"
TUNE = 0.01
BUDGETS = {0.25: "0.002407289", 0.75: "0.007407289"}
SOURCE = "triviaqa-ip-0.99_b0.01_phi0.5_ours|p9zi-latency-v6-tq"
DRIVER = "scripts/rounds/p01e-latency/driver.py"
REFERENCE = "scripts/rounds/reference_v14.py"


def _load_p01e():
    path = Path(__file__).parent.parent / "p01e-latency" / "jobs.py"
    spec = importlib.util.spec_from_file_location("p01e_u252", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUN = RUN
    return mod


P01 = _load_p01e()


def entries():
    out = []
    for phi, budget in BUDGETS.items():
        entry = copy.deepcopy(rv.SPEC[SOURCE])
        own_lat = P01.root(DATASET) / f"{CELL}_b{TUNE:g}_phi{phi:g}_node" / P01.DEEP_LAT
        entry["command"] = entry["command"].replace(entry["lat"], str(own_lat))
        entry["job"] = entry["job"].replace("phi0.5", f"phi{phi:g}")
        entry["command"] = entry["command"].replace("phi0.5", f"phi{phi:g}")
        entry["lat"] = str(own_lat)
        entry["new_budget"] = budget
        out.append(entry)
    return out


def cells(dataset):
    return [(CELL, TUNE)] if dataset == DATASET else []


def jobs(dataset, cell, budget, threads):
    return []


def _fetch(dataset):
    root = P01.root(dataset)
    check = P01.check_path(dataset, CELL)
    old = root / f"{CELL}_base_old"
    local = common.RUNS / "p01e-latency" / dataset
    rel = f"runs/final/p01e-latency/{dataset}"
    cmd = (f"mkdir -p {check.parent} {old}; "
           f"if [ -s {local}/{CELL}_nodes_check/nodes_check.json ]; then cp {local}/{CELL}_nodes_check/nodes_check.json {check}; "
           f"else aws s3 cp \"s3://$RECAL_BUCKET/{rel}/{CELL}_nodes_check/nodes_check.json\" {check} --only-show-errors; fi; "
           f"if [ -s {local}/{CELL}_base/backend_s50.json ]; then cp {local}/{CELL}_base/backend_s50.json {old}/; "
           f"else aws s3 cp \"s3://$RECAL_BUCKET/{rel}/{CELL}_base/backend_s50.json\" {old}/ --only-show-errors; fi")
    return (f"{CELL}_nodes_check", f"bash -c '{cmd}'", str(check), [])


def _reference(dataset, tag):
    root = P01.root(dataset)
    report = root / f"{CELL}_reference_{tag}" / "reference.json"
    cmd = f"{common.PY} {REFERENCE} {root / f'{CELL}_base_old'} {root / f'{CELL}_base_ref_{tag}'} {report} record"
    return (f"{CELL}_reference_{tag}", cmd, str(report), [])


def post(dataset, cell, budget, threads):
    steps = [_fetch(dataset), P01.point_step(dataset, f"{CELL}_base_ref_start", CELL, None), _reference(dataset, "start")]
    steps += [P01.point_step(dataset, f"{CELL}_b{TUNE:g}_phi{phi:g}_node", CELL, TUNE, phi) for phi in BUDGETS]
    steps += [rv.step_of(RUN, e) for e in entries()]
    steps += [P01.point_step(dataset, f"{CELL}_base_ref_end", CELL, None), _reference(dataset, "end")]
    return steps


def expected(dataset, cell, budget):
    files = [f"{CELL}_nodes_check/nodes_check.json"]
    for tag in ("start", "end"):
        files += [f"{CELL}_base_ref_{tag}/throughput.json", f"{CELL}_reference_{tag}/reference.json"]
    for phi in BUDGETS:
        files += [f"{CELL}_b{TUNE:g}_phi{phi:g}_node/{f}" for f in P01.POINT_FILES]
    return files + [f"{e['job']}/ogreedy.json" for e in entries()]
