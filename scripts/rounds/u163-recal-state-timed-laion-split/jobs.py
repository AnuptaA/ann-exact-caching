"""u163-recal-state-timed-laion-split: LAION memory split at 1% and 10%, latency only, ReCal's complete state counted where it
exceeds 5% of ReCal's share.

Shares of ReCal 1/4, 1/2, 3/4 and 1 (the node cache takes the rest, share 0 is the node cache alone). Untimed first: ReCal at 1%
share 1/4 with the state taken out of its budget (three seeds). Then timed, one step at a time: DiskANN alone (compared with the
u158 timing, reported), 1% points, then 10% points. Each ReCal point is charged the deep-query latency of the node point of the
same share measured in this session; share 1 is charged the DiskANN-alone deep query."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import state_rerun as sr

RUN = "u163-recal-state-timed-laion-split"
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
CELL = "rc-diffusiondb"


def _load_pa8():
    path = Path(__file__).parent.parent / "pa8-v6-latency" / "jobs.py"
    spec = importlib.util.spec_from_file_location("pa8_u163", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.P01.RUN = RUN
    return mod


PA8 = _load_pa8()
P01 = PA8.P01
REFERENCE = "u158-recal-state-timed-laion4"
PHIS = (0.25, 0.5, 0.75)
# complete state of the p01e share 1/4 run (seed 0), bytes; the margin is added by reduced_budget
STATE_BYTES = 3_775_040
GROWTH = 0.08
BUDGETS = (0.01, 0.1)
SEEDS = (0, 1, 2)
CHARGED = {(0.01, 0.25)}


def run_budget(budget, phi):
    if (budget, phi) in CHARGED:
        return round(sr.reduced_budget(budget * phi, STATE_BYTES, GROWTH, "laion"), 9)
    return round(budget * phi, 8)


def cells(dataset):
    return [(CELL, BUDGETS[0])] if dataset == "laion" else []


def jobs(dataset, cell, budget, threads):
    out = []
    for seed in SEEDS:
        name = f"{CELL}_b0.01_phi0.25_state_s{seed}"
        run_dir = P01.root(dataset) / name
        sets = common.base_sets(CELL, 0.01, run_dir, None, threads, seed=seed, variant=P01.DEEP.variant(dataset))
        sets = [f"budget={run_budget(0.01, 0.25):g}" if s.startswith("budget=") else s for s in sets]
        out.append((name, PA8.v6.convert(["preset=final"] + sets + ["log_served=True"])))
    return out


def check10_path(dataset):
    return P01.root(dataset) / f"{CELL}_nodes_check10" / "nodes_check.json"


def check10_step(dataset):
    phis = (0.25,) if common.DRY else PHIS
    args = ["check", "--cell", CELL, "--out", check10_path(dataset), "--budget-list", "0.01", "0.1", "--phi-budget", "0.1",
            "--phi-list", *[f"{p:g}" for p in phis]]
    return (f"{CELL}_nodes_check10", P01.drv(*args), str(check10_path(dataset)), [])


def point(dataset, budget, phi):
    name = f"{CELL}_b{budget:g}_phi{phi:g}_node"
    check = PA8.check_path(dataset, CELL) if budget == BUDGETS[0] else check10_path(dataset)
    out = P01.root(dataset) / name
    args = ["point", "--cell", CELL, "--out", out, "--check", check, "--budget", budget, "--phi", phi]
    return (name, P01.drv(*args), str(out / "throughput.json"), [])


def recal(dataset, budget, phi, threads):
    tag = f"{CELL}_b{budget:g}_phi{phi:g}"
    if phi == 1.0:
        lat = P01.root(dataset) / f"{CELL}_base_ref" / P01.DEEP_LAT
    else:
        lat = P01.root(dataset) / f"{tag}_node" / P01.DEEP_LAT
    return PA8.ours_step(dataset, f"{tag}_ours", CELL, run_budget(budget, phi), lat, threads, budget)


def reference_steps(dataset):
    out = P01.root(dataset) / f"{CELL}_base_ref"
    args = ["point", "--cell", CELL, "--out", out, "--check", PA8.check_path(dataset, CELL)]
    point_step = (f"{CELL}_base_ref", P01.drv(*args), str(out / "throughput.json"), [])
    report = P01.root(dataset) / f"{CELL}_reference" / "reference.json"
    old = P01.root(dataset) / f"{CELL}_base_ref" if common.DRY else common.RUNS / REFERENCE / dataset / f"{CELL}_base_ref"
    cmd = f"{common.PY} {HERE}/reference.py {old} {out} {report} report"
    return [point_step, (f"{CELL}_reference", cmd, str(report), [])]


def budget_steps(dataset, budget, threads):
    steps = [point(dataset, budget, 0.0)]
    for phi in PHIS:
        steps += [point(dataset, budget, phi), recal(dataset, budget, phi, threads)]
    steps.append(recal(dataset, budget, 1.0, threads))
    return steps


def post(dataset, cell, budget, threads):
    steps = []
    if common.DRY:
        steps += [P01.check_step(dataset, CELL), P01.point_step(dataset, f"{CELL}_base", CELL, None)]
    steps += reference_steps(dataset)
    if common.DRY:
        return steps + [point(dataset, 0.01, 0.5), recal(dataset, 0.01, 0.5, threads), check10_step(dataset),
                        point(dataset, 0.1, 0.25), recal(dataset, 0.1, 0.25, threads), recal(dataset, 0.1, 1.0, threads)]
    steps += budget_steps(dataset, BUDGETS[0], threads)
    steps.append(check10_step(dataset))
    steps += budget_steps(dataset, BUDGETS[1], threads)
    return steps


def expected(dataset, cell, budget):
    files = [f"{CELL}_base_ref/{f}" for f in ("throughput.json", "DONE")] + [f"{CELL}_reference/reference.json"]
    files += [f"{CELL}_b0.01_phi0.25_state_s{s}/{f}" for s in SEEDS for f in ("ogreedy.json", "DONE")]
    for b in BUDGETS:
        for phi in (0.0,) + PHIS:
            files += [f"{CELL}_b{b:g}_phi{phi:g}_node/{f}" for f in P01.POINT_FILES]
        for phi in PHIS + (1.0,):
            files += [f"{CELL}_b{b:g}_phi{phi:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
    return files
