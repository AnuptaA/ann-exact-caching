"""pbc8b-recal-state-budget: ReCal on SPACEV with its budget reduced by the state it keeps outside M.

The SPACEV cells (Zipf 0.6 and 0.99, budgets 0.3% and 1%) and MedRAG 0.03%, seeds 0-2, untimed. Each run is the source round's run with only the
budget argument changed: M minus that seed's design-level state in the source run (the overhead table's definition). The tuned
ef1 and every other setting come from the source round. The report step prints charged bytes plus state against the original M."""
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "pbc8b-recal-state-budget"
STOP_ON_FAILURE = False
HERE = f"scripts/rounds/{RUN}"
SEEDS = (0, 1, 2)
# (database size, bytes per vector in M) per dataset
GEOMETRY = {"spacev": (10_000_000, 100), "medrag": (23_888_832, 3076)}
SOURCES = {
    ("spacev-aker-0.6", 0.003): "p96-v6-newbudgets",
    ("spacev-aker-0.6", 0.01): "p94c-v6-headline-v13",
    ("spacev-aker-0.99", 0.003): "p99zzsb-v13-newbudgets099",
    ("spacev-aker-0.99", 0.01): "p99zzsa-v13-headline099",
    ("medrag-ip-100k", 0.0003): "p9zzm1-headline-v13",
}
DATASET_OF = {"spacev-aker-0.6": "spacev", "spacev-aker-0.99": "spacev", "medrag-ip-100k": "medrag"}
ORIG_RUNS = Path(os.environ.get("RECAL_ORIG_RUNS", "/data/runs/final"))
DRY_STATE_SHARE = 0.3


def cells(dataset):
    return [key for key in SOURCES if DATASET_OF[key[0]] == dataset]


def source_module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_") + "_src", Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def design_state(run_json: dict, vec_bytes: int) -> dict:
    """Largest over batches of the batch misses x K x 8, the misses x vector bytes and the scoring set (bytes)."""
    log = [e for e in run_json["log"] if e.get("aux_bytes")]
    miss = max(e["n"] - e["served"] for e in log)
    parts = dict(answers=miss * run_json["args"]["k"] * 8, miss_vectors=miss * vec_bytes,
                 scoring_set=max(e["aux_bytes"].get("scoring_set", 0) for e in log))
    return dict(parts, total=sum(parts.values()))


def charged_bytes(run_json: dict) -> float:
    return max((sum(e["charged_bytes"].values()) for e in run_json["log"] if e.get("charged_bytes")), default=0)


def source_run(rnd, dataset, name):
    return ORIG_RUNS / rnd / dataset / name / "ogreedy.json"


def reduced_budget(budget, state_bytes, dataset):
    n_db, vec_bytes = GEOMETRY[dataset]
    return budget - state_bytes / (n_db * vec_bytes)


def jobs(dataset, cell, budget, threads):
    rnd = SOURCES[(cell, budget)]
    src = source_module(rnd)
    out = []
    for name, sets in src.jobs(dataset, cell, budget, threads):
        path = source_run(rnd, dataset, name)
        if path.exists():
            reduced = reduced_budget(budget, design_state(json.loads(path.read_text()), GEOMETRY[dataset][1])["total"], dataset)
        elif common.DRY:
            reduced = budget * (1 - DRY_STATE_SHARE)
        else:
            raise SystemExit(f"{path}: the source run is missing")
        sets = [f"budget={reduced:.9f}" if s.startswith("budget=") else s for s in sets]
        sets = [f"out={common.RUNS / RUN / dataset / name}" if s.startswith("out=") else s for s in sets]
        out.append((name, sets))
    return out


def report_step(dataset, cell, budget):
    out = common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_report" / "report.json"
    cmd = f"{common.PY} {HERE}/report.py --dataset {dataset} --cell {cell} --budget {budget:g} --out {out}"
    return (f"{cell}_b{budget:g}_report", cmd, str(out), [])


def post(dataset, cell, budget, threads):
    return [report_step(dataset, cell, budget)]


def expected(dataset, cell, budget):
    names = [name for name, _ in jobs(dataset, cell, budget, 1)]
    return [f"{n}/ogreedy.json" for n in names] + [f"{cell}_b{budget:g}_report/report.json"]
