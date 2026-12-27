"""t12b-spacev-aker003-ext-confirm: SPACEV 0.6 at 0.3%, Aker. The tuning of p62-aker-newbudgets confirmed the 3 best prefix
settings on the full stream; none met the retention floor (0.89). This round keeps confirming the ranked prefix settings in
rank order, until one meets the floor or the list ends, then selects the best passing run and times it. Results and tuned files
carry their own tag (the original folders are copied, not changed). Needs RECAL_AKER_TAG; see run_cell.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "t12b-spacev-aker003-ext-confirm"
CELL = ("spacev-aker-0.6", 0.003)
HERE = f"scripts/rounds/{RUN}"
STOP_ON_FAILURE = True


def cells(dataset):
    return [CELL] if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def step_dir(dataset, cell, budget):
    return common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_aker_ext_timed"


def post(dataset, cell, budget, threads):
    out = step_dir(dataset, cell, budget)
    cmd = f"{common.PY} {HERE}/run_cell.py --cell {cell} --budget {budget:g} --out {out}"
    return [(out.name, cmd, str(out / "result.json"), [])]


def expected(dataset, cell, budget):
    return [str(step_dir(dataset, cell, budget) / "result.json")]
