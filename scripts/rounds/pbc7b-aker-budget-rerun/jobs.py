"""pbc7b-aker-budget-rerun: Aker and Proximity+ cells whose charge went over 1.01 x budget, rerun with a smaller pool.

full cells (tune, select, timed Aker and Proximity+; SPACEV 0.6 10% also the throughput replay of the cell with the new
10% recordings) and the MedRAG shift runs (stored tuned setting, shift stream). Originals are not touched: tuning files carry
their own tag and every output is under this round. See run_cell.py."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

_spec = importlib.util.spec_from_file_location("pbc7b_run_cell", Path(__file__).parent / "run_cell.py")
run_cell = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_cell)

RUN = "pbc7b-aker-budget-rerun"
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
CELLS = {
    "spacev": [("spacev-aker-0.6", 0.1, "full")],
    "laion": [("rc-diffusiondb", 0.03, "full")],
    "triviaqa": [("triviaqa-ip-0.6", 0.03, "full"), ("triviaqa-ip-0.99", 0.03, "full")],
    "medrag": [("medrag-ip-100k", 0.001, "shift")],
}
REPLAY = {"spacev-aker-0.6"}


def cells(dataset):
    return [(c, b) for c, b, _ in CELLS.get(dataset, [])]


def jobs(dataset, cell, budget, threads):
    return []


def kind_of(dataset, cell, budget):
    return next(k for c, b, k in CELLS[dataset] if c == cell and b == budget)


def rerun_step(dataset, cell, budget):
    kind = kind_of(dataset, cell, budget)
    root = run_cell.step_dir(dataset, cell, budget, kind)
    cmd = f"{common.PY} {HERE}/run_cell.py --dataset {dataset} --cell {cell} --budget {budget:g} --kind {kind}"
    return (root.name, cmd, str(root / "result.json"), [])


_P06B = []


def p06b_module():
    if not _P06B:
        spec = importlib.util.spec_from_file_location("p06b_jobs", Path(__file__).parent.parent / "p06b-replay" / "jobs.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _P06B.append(mod)
    return _P06B[0]


def replay_arms(dataset, cell, budget):
    """The arms of the cell's p06b replay, with the new recordings at this budget."""
    p06b = p06b_module()
    f01 = p06b.F01
    root = run_cell.step_dir(dataset, cell, budget, "full")
    table = p06b.derive_table(dataset)
    extra = {}
    for b in f01.replay_budgets(dataset, cell):
        if b == budget:
            extra[b] = {"aker": str(root / "aker" / "out" / "aker.json"), "proximity": str(root / "prox" / "out" / "aker.json")}
        else:
            extra[b] = dict(table.get(f"{cell}@{b:g}", {}))
            if not common.DRY and set(extra[b]) != {"aker", "proximity", "qvcache"}:
                raise SystemExit(f"{cell}@{b:g}: original recordings incomplete: {sorted(extra[b])}")
    return f01, f01.multi_arms(dataset, cell, extra)


def replay_step(dataset, cell, budget):
    f01, arms = replay_arms(dataset, cell, budget)
    out = common.RUNS / RUN / dataset / f"{cell}_replay_all" / "replay.json"
    args = ["replay", "--cell", cell, "--out", out, "--check", f01.check_path(dataset, cell)] + sum([["--arm", a] for a in arms], [])
    return (f"{cell}_replay_all", f01.drv(*args), str(out), [])


def post(dataset, cell, budget, threads):
    steps = [rerun_step(dataset, cell, budget)]
    if cell in REPLAY:
        steps.append(replay_step(dataset, cell, budget))
    return steps


def expected(dataset, cell, budget):
    root = run_cell.step_dir(dataset, cell, budget, kind_of(dataset, cell, budget))
    out = [str(root / "result.json")] + [str(root / m / "out" / "aker.json") for m in run_cell.MODES]
    if cell in REPLAY:
        out.append(f"{cell}_replay_all/replay.json")
    return out
