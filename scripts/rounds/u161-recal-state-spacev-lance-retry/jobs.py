"""u161-recal-state-spacev-lance-retry: u156 again with the reference reported, not enforced. ReCal on LanceDB, SPACEV 1%, Zipf 0.6 and 0.99,
timed with the state kept outside M taken out of the budget.

Per cell, one step at a time: LanceDB alone is timed in this session (normal and deep R = 100 queries), compared with its earlier
timing (reported; the round goes on), then ReCal's seed-0 run of u153b (Zipf 0.6) or u135 (0.99), same command and reduced budget,
with timing on, composed with this session's LanceDB latency, then the state report against M and the summary. The earlier
latency files are not touched."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import state_rerun as sr

RUN = "u161-recal-state-spacev-lance-retry"
SOURCES = {"spacev-aker-0.6": "u153b-recal-state-spacev-lance06", "spacev-aker-0.99": "u135-recal-state-spacev-lance3"}
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
BUDGET = 0.01
GROWTH = 0.05
# complete state of the LanceDB-labelled source runs (Zipf 0.6: t13c-lance-spacev-rerun seed 0)
STATE = {"spacev-aker-0.6": 2_256_668, "spacev-aker-0.99": 1_486_852}
LANCE_PY = "/dev/shm/venv-lance/bin/python"
LANCE_ENV = ("LANCE_INSTANCE_ROLE=1 LANCE_BUCKET=${RECAL_BUCKET} LANCE_PREFIX=lance/spacev LANCE_REGION=us-east-1 "
             "TMPDIR=/dev/shm/lance-tmp")
LAT_EVERY = 50
# u135's Zipf 0.6 jobs carried the DiskANN r128 labels (the v6 conversion replaced LanceDB's); the labels are LanceDB's here
LANCE_LABELS = "{res}/backends/{cell}-lance/lance.npz"
DRY_EVERY = 2000
# untimed LanceDB queries before the timed sample (the page cache may be cold after other work on the machine)
WARM = 2000
SRC = {cell: sr.load_source(rnd) for cell, rnd in SOURCES.items()}


def cells(dataset):
    return [(cell, BUDGET) for cell in STATE] if dataset == "spacev" else []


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
    sets = [f"out={out}" if s.startswith("out=") else s for s in sets]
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
