"""p63-latency-newbudgets: single-client latency at the 0.3% and 3% budgets of the SPACEV and TriviaQA cells, as p01e-latency: the
equal-memory node cache (_node) and ReCal timed (_ours, misses charged the DiskANN deep query of the cell's base node cache).
The DiskANN-alone point (_base) is p01e-latency's and is not measured again. Timed steps, serial on an idle instance.
Needs the tuning files of p60-ef1-newbudgets and p01e-latency's _base results on this instance."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import newbudgets

P01 = newbudgets.load("p01e-latency")
RUN = "p63-latency-newbudgets"
P01.RUN = RUN
P01.CELLS = {d: [(c, [b for b in newbudgets.BUDGETS]) for c in cs] for d, cs in newbudgets.CELLS.items()}
STOP_ON_FAILURE = True
cells = newbudgets.cells
jobs = P01.jobs


def base_lat(dataset, cell):
    """p01e-latency's DiskANN-alone deep latency; a dry run has no such results and measures its own."""
    rnd = RUN if common.DRY else "p01e-latency"
    return common.RUNS / rnd / dataset / f"{cell}_base" / P01.DEEP_LAT


def check_step(dataset, cell):
    out = P01.check_path(dataset, cell)
    args = ["check", "--cell", cell, "--out", out, "--budget-list", *[f"{b:g}" for b in P01.run_budgets(dataset, cell)]]
    return (f"{cell}_nodes_check", P01.drv(*args), str(out), [])


def post(dataset, cell, budget, threads):
    steps = [check_step(dataset, cell)]
    if common.DRY:
        steps.append(P01.point_step(dataset, f"{cell}_base", cell, None))
    steps += [P01.point_step(dataset, f"{cell}_b{budget:g}_node", cell, budget, 0.0),
              P01.ours_step(dataset, f"{cell}_b{budget:g}_ours", cell, budget, base_lat(dataset, cell), threads, budget)]
    return steps


def expected(dataset, cell, budget):
    files = [f"{cell}_nodes_check/{f}" for f in ("nodes_check.json", "DONE")]
    files += [f"{cell}_b{budget:g}_node/{f}" for f in P01.POINT_FILES]
    files += [f"{cell}_b{budget:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
    return files
