"""r01a-tune: for each decision cell, each pool type and each data-graph M of round r01b: the cold-start state under bytes
accounting, then tune_core.py on it with that M. The tuned search list core_ef1 is read per variant by r01b."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r01a-tune"
GRAPH_MS = (8, 16, 32)
COLD_START_QUERIES = 21000     # the cold start is at most 20,000 queries; the state is saved right after it
CELLS = {
    "spacev": [("spacev-aker-0.6", 0.01), ("spacev-aker-0.99", 0.01)],
    "triviaqa": [("triviaqa-ip-0.6", 0.01), ("triviaqa-ip-0.99", 0.01)],
    "laion": [("rc-diffusiondb", 0.01)],
    "medrag": [("medrag-ip-100k", 0.001)],
}
NATIVE_DIFFERS = ("spacev",)       # elsewhere the native type is float32: the same run twice


def variants(dataset):
    """(name, graph M, pool dtype) of every accounting variant of a dataset."""
    pools = ["float32"] + (["native"] if dataset in NATIVE_DIFFERS else [])
    return [(f"{'f32' if pool == 'float32' else pool}_m{m}", m, pool) for pool in pools for m in GRAPH_MS]


def cells(dataset):
    return CELLS[dataset]


def accounting_sets(m, pool):
    return ["memory_accounting=bytes", f"pool_dtype={pool}", f"graph_m={m}"]


def jobs(dataset, cell, budget, threads):
    out = []
    for name, m, pool in variants(dataset):
        if (common.REPO / common.tuning_file(cell, budget, name)).exists():
            continue
        run_dir = common.RUNS / RUN / dataset / f"state_{cell}_{name}"
        sets = ["preset=v9"] + common.base_sets(cell, budget, run_dir, COLD_START_QUERIES, threads, design_ef1=True)
        sets += accounting_sets(m, pool) + [f"save_state={common.state_file(cell, budget, name)}"]
        out.append((f"state_{cell}_{name}", sets))
    return out


def post(dataset, cell, budget, threads):
    """The tuning commands of a cell, one after another."""
    steps = []
    for name, m, _ in variants(dataset):
        tuning = common.tuning_file(cell, budget, name)
        cmd = (f"{common.PY} simulations/approximate_hits/tune_core.py --workload {cell} --budget {budget:g} --threads {threads} "
               f"--graph-m {m} --state {common.state_file(cell, budget, name)} --out {tuning}")
        steps.append((f"tune_{cell}_{name}", cmd, tuning, [tuning]))
    return steps
