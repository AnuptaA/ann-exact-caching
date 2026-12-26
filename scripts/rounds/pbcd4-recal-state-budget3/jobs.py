"""pbcd4-recal-state-budget3: third shrink of the pbcd1-recal-state-budget2 runs that are still over M (MedRAG 0.03%, seed 0).

As pbcd1, with the pbcd1 runs as the first iteration, a margin of 1% of the budget, and only the seeds in SEEDS."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RUN = "pbcd4-recal-state-budget3"
FIRST_ROUND = "pbcd1-recal-state-budget2"

spec = importlib.util.spec_from_file_location("pbcd4_base", Path(__file__).parent.parent / FIRST_ROUND / "jobs.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

P.RUN = RUN
P.HERE = f"scripts/rounds/{RUN}"
P.MARGIN = 0.01
P.SEEDS = (0,)
P.first_run = lambda dataset, name: P.B.ORIG_RUNS / FIRST_ROUND / dataset / name / "ogreedy.json"

STOP_ON_FAILURE = P.STOP_ON_FAILURE
SEEDS = P.SEEDS
GEOMETRY = P.GEOMETRY
SOURCES = {k: v for k, v in P.SOURCES.items() if k[0] == "medrag-ip-100k"}
source_run = P.source_run
design_state = P.design_state
charged_bytes = P.charged_bytes


def cells(dataset):
    return [key for key in SOURCES if P.DATASET_OF[key[0]] == dataset]


def jobs(dataset, cell, budget, threads):
    return P.jobs(dataset, cell, budget, threads)


def report_step(dataset, cell, budget):
    return P.report_step(dataset, cell, budget)


def post(dataset, cell, budget, threads):
    return [report_step(dataset, cell, budget)]


def expected(dataset, cell, budget):
    names = [name for name, _ in jobs(dataset, cell, budget, 1)]
    return [f"{n}/ogreedy.json" for n in names] + [f"{cell}_b{budget:g}_report/report.json"]
