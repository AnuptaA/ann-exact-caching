"""u166-recal-state-medrag-lance: ReCal on LanceDB, MedRAG 0.1%, timed with the state upper bound taken out of the budget.

LanceDB alone is timed in this session (normal and deep R = 100 queries, 2,000 warm-up queries first) and compared with its earlier
timing (reported; the round goes on). Then ReCal's seed-0 run of p9zzm9-lance-v13 with Lance labels and the reduced budget, timing
on, every miss charged this session's LanceDB normal mean; then the state report and the summary."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import state_rerun as sr

RUN = "u166-recal-state-medrag-lance"
SOURCES = {"medrag-ip-100k": "p9zzm9-lance-v13"}
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
BUDGET = 0.001
GROWTH = 0.10
REDUCED = 0.000938021
# state upper bound of the headline cell (1,346 vectors of 3,076 B)
STATE = {"medrag-ip-100k": 1_346 * 3076}
LANCE_PY = "/dev/shm/venv-lance/bin/python"
LANCE_ENV = ("LANCE_INSTANCE_ROLE=1 LANCE_BUCKET=${RECAL_BUCKET} LANCE_PREFIX=lance/medrag LANCE_REGION=us-east-1 "
             "TMPDIR=/dev/shm/lance-tmp")
LAT_EVERY = 50
# u135's Zipf 0.6 jobs carried the DiskANN r128 labels (the v6 conversion replaced LanceDB's); the labels are LanceDB's here
LANCE_LABELS = "{res}/backends/{cell}-lance/lance.npz"
DRY_EVERY = 2000
# untimed LanceDB queries before the timed sample (the page cache may be cold after other work on the machine)
WARM = 2000
SRC = {cell: sr.load_source(rnd) for cell, rnd in SOURCES.items()}


def cells(dataset):
    return [(cell, BUDGET) for cell in STATE] if dataset == "medrag" else []


def jobs(dataset, cell, budget, threads):
    return []


def root(dataset):
    return common.RUNS / RUN / dataset


def run_name(cell):
    return f"{cell}_R100_lancepq_timed_s0"


def meta(dataset, cell, budget):
    return [(run_name(cell), budget, STATE[cell] * (1 + GROWTH))]


def alone_step(dataset, cell):
    out = root(dataset) / f"{cell}_lance_alone"
    extra = f" --every {DRY_EVERY} --warm 50" if common.DRY else f" --warm {WARM}"
    cmd = (f"mkdir -p /dev/shm/lance-tmp && {LANCE_ENV} PYTHONPATH=. {LANCE_PY} "
           f"simulations/approximate_hits/lance/lance_depth_latency.py --workload {cell} --depths 100 --out {out}{extra}")
    return (f"{cell}_lance_alone", cmd, str(out / "lance_depth_latency.json"), [])


def recal_step(dataset, cell, threads):
    source_name = f"{cell}_R100_lancepq_s0"
    sets = next((s for n, s in SRC[cell].jobs(dataset, cell, budget_of(cell), threads) if n == source_name), None)
    if sets is None:
        raise SystemExit(f"{SOURCES[cell]} has no job {source_name}")
    name = run_name(cell)
    lat = root(dataset) / f"{cell}_lance_alone" / "lat_normal.npy"
    out = common.RUNS / RUN / dataset / name
    sets = [f"out={out}" if s.startswith("out=") else f"budget={REDUCED:g}" if s.startswith("budget=") else s for s in sets]
    sets = [f"backend_file={LANCE_LABELS.format(res=common.RES, cell=cell)}" if s.startswith("backend_file=") else s for s in sets]
    sets += [f"timing_compose={lat}", "timing_every=1", f"timing_compose_every={LAT_EVERY}", "log_served=True"]
    return (name, common.run_command(sets), str(out / "ogreedy.json"), [])


def budget_of(cell):
    return BUDGET


def post(dataset, cell, budget, threads):
    r = root(dataset)
    alone = r / f"{cell}_lance_alone" / "lance_depth_latency.json"
    ref = r / f"{cell}_reference" / "reference.json"
    mode = "report"
    state = r / f"{cell}_b{budget:g}_report" / "report.json"
    summary = r / f"{cell}_summary" / "summary.json"
    run = r / run_name(cell) / "ogreedy.json"
    py = f"{common.PY} {HERE}/lance_session.py"
    return [
        alone_step(dataset, cell),
        (f"{cell}_reference", f"{py} reference {cell} {alone} {ref} {mode}", str(ref), []),
        recal_step(dataset, cell, threads),
        (f"{cell}_b{budget:g}_report",
         f"{common.PY} scripts/rounds/state_rerun_report.py {RUN} --dataset {dataset} --cell {cell} --budget {budget:g} --out {state}",
         str(state), []),
        (f"{cell}_summary", f"{py} summary {cell} {alone} {run} {state} {summary}", str(summary), []),
    ]


def expected(dataset, cell, budget):
    name = run_name(cell)
    return [f"{cell}_lance_alone/lance_depth_latency.json", f"{cell}_reference/reference.json", f"{name}/ogreedy.json",
            f"{name}/DONE", f"{cell}_b{budget:g}_report/report.json", f"{cell}_summary/summary.json"]
