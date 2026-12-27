"""Round definition shared by the LanceDB baseline rounds: per cell an untimed Aker + Proximity+ step, an untimed QVCache step and
a timed step for the settings the first two changed. See lance_baselines.py."""
import os
from pathlib import Path

import common

BUDGETS = {
    "spacev": [("spacev-aker-0.6", 0.01), ("spacev-aker-0.6", 0.1), ("spacev-aker-0.99", 0.01), ("spacev-aker-0.99", 0.1)],
    "triviaqa": [("triviaqa-ip-0.6", 0.01), ("triviaqa-ip-0.6", 0.1), ("triviaqa-ip-0.99", 0.01), ("triviaqa-ip-0.99", 0.1)],
    "laion": [("rc-diffusiondb", 0.01), ("rc-diffusiondb", 0.1)],
    "medrag": [("medrag-ip-100k", 0.001), ("medrag-ip-100k", 0.003)],
}
HERE = "scripts/rounds/lance_baselines.py"


def cells(dataset):
    """triviaqa2 runs the triviaqa script; it gets no cells unless RECAL_LB_TRIVIAQA2=1, which then moves the 0.99 cells there."""
    chosen = BUDGETS.get(dataset, [])
    if dataset == "triviaqa":
        on_second = os.environ.get("RECAL_S3_LABEL") == "triviaqa2"
        split = os.environ.get("RECAL_LB_TRIVIAQA2") == "1"
        chosen = [c for c in chosen if not split or c[0].endswith("0.99") == on_second]
        if on_second and not split:
            chosen = []
    return chosen


def jobs(dataset, cell, budget, threads):
    return []


def step_dir(run, dataset, cell, budget, kind):
    return common.RUNS / run / dataset / f"{cell}_b{budget:g}_{kind}"


def post(run, dataset, cell, budget, threads):
    aker, qv, timed = (step_dir(run, dataset, cell, budget, k) for k in ("lance_aker", "lance_qv", "lance_timed_new"))
    args = f"--cell {cell} --budget {budget:g}"
    py = common.PY
    return [
        (aker.name, f"{py} {HERE} aker {args} --out {aker}", str(aker / "result.json"), []),
        (qv.name, f"{py} {HERE} qv {args} --out {qv}", str(qv / "result.json"), []),
        (timed.name, f"{py} {HERE} timed-new {args} --aker-dir {aker} --qv-dir {qv} --out {timed}", str(timed / "result.json"), []),
    ]


def expected(dataset, cell, budget):
    return []
