"""p38-qv-reselect: the T-sweep points of p04-qvcache whose chosen setting misses its target on the full stream.

qv_det_final.py confirms only the three settings with the best prefix hit rate among those that meet the target on the 40,000-query
prefix. At T = 0.8 and 0.85 those are aggressive settings whose retention falls on the full stream, while settings chosen for
higher targets (full-stream runs are shared across targets) already meet the lower target. Per cell and target: a table of the
prefix and full-stream runs, then qv_det_final.py again with --top 10 and --pool-full (the ten best prefix settings on the full
stream; selection among all full-stream runs of the cell), written to final_T<target>_reselect.json. Untimed. The cell folder of
p04-qvcache is reused (finished runs are skipped); earlier final files are kept."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

RUN = "p38-qv-reselect"
SIM = f"{common.PY} simulations/approximate_hits"
TOP = 10
# cell, budget -> targets whose p04 result misses them on the full stream
AFFECTED = {
    "triviaqa": {("triviaqa-ip-0.6", 0.01): (0.8, 0.85), ("triviaqa-ip-0.99", 0.01): (0.8, 0.85)},
    "medrag": {("medrag-ip-100k", 0.001): (0.8, 0.85, 0.95)},
}


def cells(dataset):
    return list(AFFECTED.get(dataset, {}))


def jobs(dataset, cell, budget, threads):
    return []


def expected(dataset, cell, budget):
    return []


def table_step(dataset, cell, budget, when):
    name = f"{cell}_b{budget:g}_runs_{when}"
    out = common.RUNS / RUN / dataset / name / "runs.json"
    cmd = f"{bs.qv_env(10)} {SIM}/qv_run_table.py {cell}:{budget:g} --out {out}"
    return (name, cmd, str(out), [])


def final_step(dataset, cell, budget, target):
    d = bs.qv_cell_dir(cell, budget)
    result = d / f"final_T{target:g}_reselect.json"
    name = f"{cell}_b{budget:g}_final_T{target:g}_reselect"
    cmd = (f"{bs.qv_env(10, bs.QV_TUNE_CPUSET)} {SIM}/qv_det_final.py {cell}:{budget:g} --workers {bs.TUNE_WORKERS[dataset]} "
           f"--target {target:g} --tol {bs.QV_TOL:g} --prefix _q{bs.qv_prefix()} --top {TOP} --pool-full --out-suffix _reselect")
    return (name, cmd, str(result), [str(result)])


def post(dataset, cell, budget, threads):
    steps = [table_step(dataset, cell, budget, "before")]
    steps += [final_step(dataset, cell, budget, t) for t in AFFECTED[dataset][(cell, budget)]]
    return steps + [table_step(dataset, cell, budget, "after")]
