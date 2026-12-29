"""Data updates on DiskANN (FreshDiskANN-style backend, labels from fresh_backend.py in stream order).
SPACEV and TriviaQA Zipf 0.6 at 1%, shell inserts and deletes, gradual and burst. ReCal: seeds 0 and 1, variants debt (final),
none (recalibration only) and frozen (lambda frozen at the change), --deliver-updates request. Baselines: Aker and Proximity+
at their tuned settings, labels refreshed per request. RECAL_UPD_MAXQ limits the stream (dry runs); RECAL_UPD_SCHEDULES and
RECAL_UPD_SEEDS pick a subset."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import baselines
import common

_run_command = common.run_command
common.run_command = lambda sets: _run_command(sets).replace(
    "simulations/approximate_hits/online_sim.py", "simulations/approximate_hits/insert_pairs.py")

RUN = Path(__file__).parent.name
CELLS = {"spacev": ("spacev-aker-0.6", 0.01), "triviaqa": ("triviaqa-ip-0.6", 0.01)}
EF1 = {"spacev": 16}
SCHEDULES = tuple(os.environ.get("RECAL_UPD_SCHEDULES", "burst,gradual").split(","))
SEEDS = tuple(int(x) for x in os.environ.get("RECAL_UPD_SEEDS", "0,1").split(","))
VARIANTS = tuple(os.environ.get("RECAL_UPD_VARIANTS", "debt,none,frozen").split(","))
MAXQ = int(os.environ.get("RECAL_UPD_MAXQ", "0")) or None
BURST_AT = 40000
FREEZE_AT = {"burst": BURST_AT, "gradual": 20000}
DEBT_OFF = ["debt_budget=0", "debt_auto=False"]
MODES = tuple(m for m in os.environ.get("RECAL_UPD_MODES", "aker,prox").split(",") if m)
WARMUP = 19996
STOP_ON_FAILURE = False


def cells(dataset):
    return [CELLS[dataset]] if dataset in CELLS else []


def labels_dir(dataset, schedule):
    return f"{common.RES}/backends/{dataset}-upd-{schedule}"


def variants(schedule):
    return {"frozen": DEBT_OFF + [f"freeze_lambda_at={FREEZE_AT[schedule]}"], "none": list(DEBT_OFF), "debt": []}


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in SEEDS:
        for schedule in SCHEDULES:
            for variant, extra in variants(schedule).items():
                if variant not in VARIANTS:
                    continue
                name = f"{cell}_upd_{schedule}_{variant}_s{seed}"
                sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, MAXQ, threads, seed=seed,
                                        labels=False, design_ef1=True, deep=common.deep_for(cell))
                if dataset in EF1:
                    sets.append(f"core_ef1={EF1[dataset]}")
                sets += ["data_change=shell", f"schedule={schedule}", "deliver_updates=request",
                         f"backend_stream_labels={labels_dir(dataset, schedule)}"]
                out.append((name, [f"preset={common.PRESET_V6}"] + sets + extra))
    return out


def tuned_aker(cell, budget):
    data = json.loads((common.REPO / bs.tuned_path("aker", cell, budget, bs.T0, 10)).read_text())
    return {m: {"series": data[m]["series"], "frac": data[m]["x"], "pool_frac": data.get("pool_frac")} for m in ("aker", "prox")}


def post(dataset, cell, budget, threads):
    settings = tuned_aker(cell, budget)
    limit = ["--max-requests", str(MAXQ)] if MAXQ else []
    steps = []
    for schedule in SCHEDULES:
        for mode in MODES:
            name = f"{cell}_upd_{schedule}_{mode}"
            out = str(common.RUNS / RUN / dataset / name / "aker.json")
            extra = ["--stream", "trace", "--warmup", str(WARMUP), "--data-change", "shell", "--schedule", schedule,
                     "--backend-stream-labels", labels_dir(dataset, schedule)] + limit
            cmd = baselines.eval_aker_command(mode, settings[mode], f"{common.RES}/online/{cell}", budget, 0, out, extra)
            steps.append((name, cmd, out, []))
    return steps


def expected(dataset, cell, budget):
    return []
