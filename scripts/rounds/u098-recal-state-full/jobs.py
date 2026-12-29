"""u098-recal-state-full: ReCal reruns with the complete state kept outside M taken out of the budget.

Each run is its headline run with only the budget argument changed: M minus one value per cell, the largest complete state of
the cell's headline seeds (cand_ids + scoring_set + cal_labels + credits + the batch misses' vectors, largest over batches)
plus a margin for the state growing as the cache shrinks, as in pbc8b. Seeds 0-2, untimed, same R, cap, ef1 and preset as the headline job. The report step prints charged bytes plus the
rerun's own complete state against the original M."""
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "u098-recal-state-full"
STOP_ON_FAILURE = False
HERE = f"scripts/rounds/{RUN}"
SEEDS = (0, 1, 2)
# dataset -> (database size, bytes per vector in M)
GEOMETRY = {"spacev": (10_000_000, 100), "medrag": (23_888_832, 3076), "triviaqa": (10_000_000, 3076),
            "laion": (9_646_707, 2048)}
DATASET_OF = {"spacev-aker-0.6": "spacev", "spacev-aker-0.99": "spacev", "medrag-ip-100k": "medrag",
              "triviaqa-ip-0.6": "triviaqa", "rc-diffusiondb": "laion"}
# (cell, budget) -> (headline round, state subtracted from M in bytes)
CELL_STATE = {
    ("spacev-aker-0.6", 0.003): ("p96-v6-newbudgets", 2_453_672),
    ("spacev-aker-0.6", 0.01): ("p94c-v6-headline-v13", 2_352_750),
    ("spacev-aker-0.6", 0.03): ("p96-v6-newbudgets", 2_250_290),
    ("spacev-aker-0.99", 0.003): ("p99zzsb-v13-newbudgets099", 1_593_680),
    ("spacev-aker-0.99", 0.01): ("p99zzsa-v13-headline099", 1_487_870),
    ("rc-diffusiondb", 0.003): ("pb1-v6-headline", 4_029_572),
    ("triviaqa-ip-0.6", 0.003): ("p9zle-headline-v13-tq", 5_124_032),
    ("medrag-ip-100k", 0.0003): ("p9zzm1-headline-v13", 2_968_568),
    # one seed's state is not fully readable: its upper bound, 1,346 vectors, is subtracted
    ("medrag-ip-100k", 0.001): ("p9zzm1-headline-v13", 1_346 * 3076),
}
# Margin as a share of the cell's state. pbc8b's first shrink grew the state by up to 3.0% (SPACEV 0.6 at 0.3%), 1.3% (0.6 at 1%),
# 5.4% (0.99 at 0.3%), 0.7% (0.99 at 1%) and 7.0% (MedRAG 0.03%): 1.5x that with a floor of 5%, 8% for cells pbc8b did not cover,
# and 12% for MedRAG 0.03% (its second shrink grew one seed by 17.5%).
GROWTH = {
    ("spacev-aker-0.6", 0.003): 0.05,
    ("spacev-aker-0.6", 0.01): 0.05,
    ("spacev-aker-0.6", 0.03): 0.08,
    ("spacev-aker-0.99", 0.003): 0.085,
    ("spacev-aker-0.99", 0.01): 0.05,
    ("rc-diffusiondb", 0.003): 0.08,
    ("triviaqa-ip-0.6", 0.003): 0.08,
    ("medrag-ip-100k", 0.0003): 0.12,
    ("medrag-ip-100k", 0.001): 0.10,
}
SOURCES = {key: rnd for key, (rnd, _) in CELL_STATE.items()}
ORIG_RUNS = Path(os.environ.get("RECAL_ORIG_RUNS", "/data/runs/final"))


def cells(dataset):
    return [key for key in CELL_STATE if DATASET_OF[key[0]] == dataset]


def source_module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_") + "_src", Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def complete_state(run_json: dict, vec_bytes: int) -> dict:
    """Parts and total (bytes) of the batch with the largest sum of the logged working state and the misses' vectors."""
    best = None
    for e in run_json["log"]:
        aux = e.get("aux_bytes")
        if not aux:
            continue
        parts = {k: aux.get(k, 0) for k in common.WORKING_STATE}
        parts["miss_vectors"] = (e["n"] - e["served"]) * vec_bytes
        total = sum(parts.values())
        if best is None or total > best["total"]:
            best = dict(parts, total=total)
    return best if best is not None else dict(total=0)


def charged_bytes(run_json: dict) -> float:
    return max((sum(e["charged_bytes"].values()) for e in run_json["log"] if e.get("charged_bytes")), default=0)


def subtracted_bytes(cell, budget):
    """The cell's state plus its margin."""
    return CELL_STATE[(cell, budget)][1] * (1 + GROWTH[(cell, budget)])


def reduced_budget(cell, budget, dataset):
    n_db, vec_bytes = GEOMETRY[dataset]
    return budget - subtracted_bytes(cell, budget) / (n_db * vec_bytes)


def jobs(dataset, cell, budget, threads):
    reduced = reduced_budget(cell, budget, dataset)
    out = []
    for name, sets in source_module(SOURCES[(cell, budget)]).jobs(dataset, cell, budget, threads):
        sets = [f"budget={reduced:.9f}" if s.startswith("budget=") else s for s in sets]
        sets = [f"out={common.RUNS / RUN / dataset / name}" if s.startswith("out=") else s for s in sets]
        out.append((name, sets))
    return out


def headline_job(rnd, dataset, name):
    """The headline job's job.json from this machine, else from S3; None when neither has it."""
    path = ORIG_RUNS / rnd / dataset / name / "job.json"
    if path.exists():
        return json.loads(path.read_text())
    label = os.environ.get("RECAL_S3_LABEL", dataset)
    uri = f"s3://{os.environ['RECAL_BUCKET']}/runs/final/{rnd}/{label}/{name}/job.json"
    done = subprocess.run(["aws", "s3", "cp", "--only-show-errors", uri, "-"], capture_output=True)
    return json.loads(done.stdout) if done.returncode == 0 and done.stdout else None


def mask_budget_out(command: str) -> str:
    return re.sub(r"--(budget|out) \S+", r"--\1 X", command)


def same_command(rnd, dataset, name, new_job: dict):
    """True when the new job's command equals the headline's except --budget and --out; None without the headline job."""
    old = headline_job(rnd, dataset, name)
    return None if old is None else mask_budget_out(old["command"]) == mask_budget_out(new_job["command"])


def report_step(dataset, cell, budget):
    out = common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_report" / "report.json"
    cmd = f"{common.PY} {HERE}/report.py --dataset {dataset} --cell {cell} --budget {budget:g} --out {out}"
    return (f"{cell}_b{budget:g}_report", cmd, str(out), [])


def post(dataset, cell, budget, threads):
    return [report_step(dataset, cell, budget)]


def expected(dataset, cell, budget):
    names = [name for name, _ in jobs(dataset, cell, budget, 1)]
    return [f"{n}/ogreedy.json" for n in names] + [f"{cell}_b{budget:g}_report/report.json"]
