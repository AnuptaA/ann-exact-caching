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
    """RECAL_LB_ZIPF (0.6 or 0.99) keeps one TriviaQA workload; the triviaqa2 label has no cells unless it is set."""
    chosen = BUDGETS.get(dataset, [])
    if dataset == "triviaqa":
        zipf = os.environ.get("RECAL_LB_ZIPF")
        if zipf:
            chosen = [c for c in chosen if c[0].endswith(zipf)]
        elif os.environ.get("RECAL_S3_LABEL") == "triviaqa2":
            chosen = []
    return chosen


def jobs(dataset, cell, budget, threads):
    return []


def step_dir(run, dataset, cell, budget, kind):
    return common.RUNS / run / dataset / f"{cell}_b{budget:g}_{kind}"


def post(run, dataset, cell, budget, threads, preflight=False):
    aker, qv, timed = (step_dir(run, dataset, cell, budget, k) for k in ("lance_aker", "lance_qv", "lance_timed_new"))
    args = f"--cell {cell} --budget {budget:g}"
    py = common.PY
    steps = []
    if preflight:
        check = step_dir(run, dataset, cell, budget, "lance_preflight")
        steps.append((check.name, f"{py} {HERE} preflight {args} --out {check}", str(check / "result.json"), []))
    return steps + [
        (aker.name, f"{py} {HERE} aker {args} --out {aker}", str(aker / "result.json"), []),
        (qv.name, f"{py} {HERE} qv {args} --out {qv}", str(qv / "result.json"), []),
        (timed.name, f"{py} {HERE} timed-new {args} --aker-dir {aker} --qv-dir {qv} --out {timed}", str(timed / "result.json"), []),
    ]


def expected(dataset, cell, budget):
    return []
