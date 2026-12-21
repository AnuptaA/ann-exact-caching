"""p11-updates: data updates on the exact backend (as the reference design; an exception to the DiskANN labels).
SPACEV Zipf 0.6 and TriviaQA Zipf 0.6 at 1%, shell inserts and deletes (11% of the database), gradual and burst (burst at request
40,000), seeds 0 and 1, full streams. Ours: the final rules (refill deletes, center-hnsw inserts, damage budget) and the reference design's variants
frozen (lambda frozen at the change), none (recalibration only), hold (known change, zero risk), hold_debt. Baselines (post, one
run each, the tuned setting): Aker, Aker with reserve 10, Proximity+ through the authors' library; QVCache has no update path.
Hold applies to the burst only (a gradual change has no large batch to react to)."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baselines
import common

RUN = "p11-updates"
SEEDS = (0, 1)
SCHEDULES = ("gradual", "burst")
BURST_AT = 40000
FREEZE_AT = {"burst": BURST_AT, "gradual": 20000}
DRY_QUERIES = BURST_AT + 5000
DEBT_OFF = ["debt_budget=0", "debt_auto=False"]
HOLD = ["reset_on_change=0.001", "alarm_mode=hold"]
CELLS = {"spacev": ("spacev-aker-0.6", 0.01), "triviaqa": ("triviaqa-ip-0.6", 0.01)}
BASELINE_ARMS = (("aker", "aker", 0), ("aker_d10", "aker", 10), ("prox", "prox", 0))
WARMUP = 19996
OWN_CODES = ["core_shell_code=sq", "f=0.85"]      # the exact backend has no PQ codes: own 4-bit shell codes


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VARIANT = _module("r04-deeplist").variant


def variants(schedule):
    """Variant name -> extra options on top of the final preset."""
    out = {"frozen": DEBT_OFF + [f"freeze_lambda_at={FREEZE_AT[schedule]}"], "none": list(DEBT_OFF), "debt": []}
    if schedule == "burst":
        out["hold"] = DEBT_OFF + HOLD
        out["hold_debt"] = list(HOLD)
    return out


def cells(dataset):
    return [CELLS[dataset]] if dataset in CELLS else []


def max_queries():
    return DRY_QUERIES if common.DRY else None


def jobs(dataset, cell, budget, threads):
    baselines.tuned(cell, budget)     # fail before the runs when the Phase 7 settings are missing
    out = []
    for seed in SEEDS:
        for schedule in SCHEDULES:
            for variant, extra in variants(schedule).items():
                name = f"{cell}_upd_{schedule}_{variant}_s{seed}"
                sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, max_queries(), threads, seed=seed,
                                        labels=False, variant=VARIANT(dataset))
                out.append((name, ["preset=final"] + sets + OWN_CODES + ["data_change=shell", f"schedule={schedule}"] + extra))
    return out


def baseline_name(cell, schedule, arm):
    return f"{cell}_upd_{schedule}_{arm}"


def post(dataset, cell, budget, threads):
    settings = baselines.tuned(cell, budget)
    steps = []
    limit = ["--max-requests", str(DRY_QUERIES)] if common.DRY else []
    for schedule in SCHEDULES:
        for arm, mode, delta in BASELINE_ARMS:
            name = baseline_name(cell, schedule, arm)
            out = str(common.RUNS / RUN / dataset / name / "aker.json")
            extra = ["--stream", "trace", "--warmup", str(WARMUP), "--data-change", "shell", "--schedule", schedule] + limit
            cmd = baselines.eval_aker_command(mode, settings[mode], f"{common.RES}/online/{cell}", budget, delta, out, extra)
            steps.append((name, cmd, out, []))
    return steps


def expected(dataset, cell, budget):
    """Files (relative to RUNS/p11-updates/<dataset>) of a complete cell."""
    files = []
    for seed in SEEDS:
        for schedule in SCHEDULES:
            for variant in variants(schedule):
                run = f"{cell}_upd_{schedule}_{variant}_s{seed}"
                files += [f"{run}/ogreedy.json", f"{run}/DONE"]
    for schedule in SCHEDULES:
        for arm, _, _ in BASELINE_ARMS:
            run = baseline_name(cell, schedule, arm)
            files += [f"{run}/aker.json", f"{run}/DONE"]
    return files
