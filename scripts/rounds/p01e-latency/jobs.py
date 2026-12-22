"""p01e-latency (Phase 1): latency and throughput against DiskANN, with the equal-memory node cache.

Per cell and budget (all steps serial, on an idle instance, every arm in one session):
  <cell>_base                  DiskANN alone at its base node cache: single client latency, 1 and 16 client throughput
  <cell>_b<b>_node             DiskANN with the base cache plus the budget's memory as nodes (phi = 0), same measurements
  <cell>_b<b>_ours             ReCal timed (final preset, every request, misses charged the base deep query latency), phi = 1
  <cell>_replay_ours           one replay per cell: arms none, node@<b> (equal-memory node cache) and ours@<b> for the replay
                               budgets (1% and 10%; MedRAG 0.1% and 0.3%), all in one invocation, so the throughput ratios compare
                               one session
At the decision budget also the phi sweep, phi in 0.25, 0.5, 0.75 (ReCal gets phi * b, the node cache the rest; phi 0 and 1 are the
_node and _ours steps above):
  <cell>_b<b>_phi<p>_node / _ours / _replay
Per cell, after the last budget: <cell>_miss_fetch (miss_fetch.json: the rule's choice from the measured normal and deep latency)
and <cell>_stop_rule, stop.json at the decision budget (node cache not behind ReCal: "stop": true).
Baseline arms (aker, proximity, qvcache) are replayed in p06b-replay, after their Phase 7 tuning.

Inputs (all under RECAL_RES, as for the other rounds): online/<cell> prep, backends/<cell>/diskann.npz and node_cache.json,
the cell's DiskANN index and PQ folder, tuning_core/<cell>/b<budget>_<variant>.json at every budget (e01-tune-budgets writes the missing ones; no file stops
the round; the phi sweep, ReCal at phi * b, uses the file of b). RECAL_F01_SAMPLE (default 5000) is the first node-cache sample size tried (0: the index's own sample); the <cell>_nodes_check
step raises it (x4, x16, the index's own) until DiskANN loads as many nodes as are charged at every count, and fails if it never does;
RECAL_F01_TIMING_EVERY (default 1: the replay needs every request) and RECAL_F01_REPLAY_N (default all)."""
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p01e-latency"
STOP_ON_FAILURE = True      # timed steps need the node check and an idle machine: nothing runs after a failed step
DRIVER = "scripts/rounds/p01e-latency/driver.py"
CELLS = {
    "spacev": [("spacev-aker-0.6", [0.01, 0.1]), ("spacev-aker-0.99", [0.01, 0.1])],
    "triviaqa": [("triviaqa-ip-0.6", [0.01, 0.1]), ("triviaqa-ip-0.99", [0.01, 0.1])],
    "laion": [("rc-diffusiondb", [0.01, 0.003, 0.03, 0.1])],
    "medrag": [("medrag-ip-100k", [0.001, 0.0003, 0.003])],
}
PHIS = (0.25, 0.5, 0.75)
DRY_PHIS = (0.5,)
# Budgets that get a throughput replay (the latency steps run at every budget): 1% and 10%; MedRAG its two matching budgets.
REPLAY_BUDGETS = {"spacev": (0.01, 0.1), "triviaqa": (0.01, 0.1), "laion": (0.01, 0.1), "medrag": (0.001, 0.003)}
TIMING_EVERY = int(os.environ.get("RECAL_F01_TIMING_EVERY", 1))
DEEP_LAT = "backend_deep_lat.npy"


def compose_every():
    """Spacing of the requests the DiskANN-alone points time (driver.py SAMPLE_EVERY)."""
    return 500 if common.DRY else 50


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _module("r04-deeplist")


def cells(dataset):
    """Decision budget first (the dry run takes the first entry); ReCal budgets of one cell are consecutive."""
    return [(cell, b) for cell, budgets in CELLS[dataset] for b in budgets]


def budgets(dataset, cell):
    return dict(CELLS[dataset])[cell]


def decision(dataset, cell):
    return budgets(dataset, cell)[0]


def phis():
    return DRY_PHIS if common.DRY else PHIS


def root(dataset):
    return common.RUNS / RUN / dataset


def jobs(dataset, cell, budget, threads):
    return []


def drv(*args):
    return f"{common.PY} {DRIVER} " + " ".join(str(a) for a in args)


def check_path(dataset, cell):
    return root(dataset) / f"{cell}_nodes_check" / "nodes_check.json"


def check_step(dataset, cell):
    """Every node count of the cell (base, each budget at phi 0, the phi sweep) must load in full; the sample is raised until it does."""
    out = check_path(dataset, cell)
    args = ["check", "--cell", cell, "--out", out, "--budget-list", *[f"{b:g}" for b in run_budgets(dataset, cell)],
            "--phi-budget", f"{decision(dataset, cell):g}", "--phi-list", *[f"{p:g}" for p in phis()]]
    return (f"{cell}_nodes_check", drv(*args), str(out), [])


def point_step(dataset, name, cell, budget, phi=None):
    out = root(dataset) / name
    args = ["point", "--cell", cell, "--out", out, "--check", check_path(dataset, cell)]
    if budget is not None:
        args += ["--budget", budget]
    if phi is not None:
        args += ["--phi", phi]
    return (name, drv(*args), str(out / "throughput.json"), [])


def ours_step(dataset, name, cell, budget_run, lat_file, threads, tune_budget):
    """ReCal timed at budget_run: core_ef1 tuned for tune_budget (e01-tune-budgets; a missing file stops the round).

    A miss is charged lat_file, the DiskANN deep query (k = R at max(L, R)) of the same node count: DiskANN returns the whole deep
    list from one query, so that is the path a miss takes (sync)."""
    run_dir = root(dataset) / name
    sets = common.base_sets(cell, tune_budget, run_dir, None, len(common.block_cores("recal")), seed=0, variant=DEEP.variant(dataset))
    sets = [f"budget={budget_run:g}" if s.startswith("budget=") else s for s in sets]
    sets += ["R=100", "max_ball_k=50", f"timing_compose={lat_file}", f"timing_compose_every={compose_every()}",
             f"timing_every={TIMING_EVERY}", "log_served=True"]
    return (name, common.pin_command(common.run_command(["preset=final"] + sets), "recal"), str(run_dir / "ogreedy.json"), [])


def replay_step(dataset, name, cell, arms, budget=None, phi=None, node_budgets=()):
    out = root(dataset) / name / "replay.json"
    args = ["replay", "--cell", cell, "--out", out, "--check", check_path(dataset, cell)]
    if budget is not None:
        args += ["--budget", budget]
    if phi is not None:
        args += ["--phi", phi]
    for b in node_budgets:
        args += ["--node-budget", f"{b:g}"]
    for arm in arms:
        args += ["--arm", arm]
    return (name, drv(*args), str(out), [])


def is_last_budget(dataset, cell, budget):
    return common.DRY or budget == budgets(dataset, cell)[-1]


def run_budgets(dataset, cell):
    return budgets(dataset, cell)[:1] if common.DRY else budgets(dataset, cell)


def replay_budgets(dataset, cell):
    """The budgets run in this call of the round that also get a throughput replay."""
    return [b for b in run_budgets(dataset, cell) if b in REPLAY_BUDGETS[dataset]]


def multi_arms(dataset, cell, extra=None):
    """none plus ours@<b> for every replay budget run in this call of the round (the dry run has one)."""
    bs = replay_budgets(dataset, cell)
    arms = ["none"]
    for b in bs:
        arms.append(f"ours@{b:g}={root(dataset) / f'{cell}_b{b:g}_ours' / 'ogreedy.json'}")
        for arm, path in (extra or {}).get(b, {}).items():
            arms.append(f"{arm}@{b:g}={path}")
    return arms


def post(dataset, cell, budget, threads):
    base_lat = root(dataset) / f"{cell}_base" / DEEP_LAT
    steps = [check_step(dataset, cell)]
    if budget == budgets(dataset, cell)[0]:
        steps.append(point_step(dataset, f"{cell}_base", cell, None))
    steps.append(point_step(dataset, f"{cell}_b{budget:g}_node", cell, budget, 0.0))
    steps.append(ours_step(dataset, f"{cell}_b{budget:g}_ours", cell, budget, base_lat, threads, budget))
    if budget == decision(dataset, cell):
        for phi in phis():
            tag = f"{cell}_b{budget:g}_phi{phi:g}"
            node_lat = root(dataset) / f"{tag}_node" / DEEP_LAT
            steps.append(point_step(dataset, f"{tag}_node", cell, budget, phi))
            steps.append(ours_step(dataset, f"{tag}_ours", cell, round(budget * phi, 8), node_lat, threads, budget))
            ours = root(dataset) / f"{tag}_ours" / "ogreedy.json"
            steps.append(replay_step(dataset, f"{tag}_replay", cell, ["none", f"ours_phi{phi:g}={ours}"], budget, phi))
    if is_last_budget(dataset, cell, budget):
        steps.append(replay_step(dataset, f"{cell}_replay_ours", cell, multi_arms(dataset, cell),
                                 node_budgets=replay_budgets(dataset, cell)))
        steps.append(miss_fetch_step(dataset, cell))
        steps.append(stop_rule_step(dataset, cell))
    return steps


def miss_fetch_step(dataset, cell):
    """The miss-fetch rule (miss_fetch.py) on the cell's measured normal and deep DiskANN latency; fails when either is missing."""
    out = root(dataset) / f"{cell}_miss_fetch" / "miss_fetch.json"
    cmd = f"{common.PY} scripts/rounds/p01e-latency/summary.py {root(dataset)} --miss-fetch {cell} {out}"
    return (f"{cell}_miss_fetch", cmd, str(out), [str(out)])


def stop_rule_step(dataset, cell):
    """Phase 1 stop rule at the cell's decision budget: node cache not behind ReCal (latency or replay qps) writes a flagged record."""
    out = root(dataset) / f"{cell}_stop_rule" / "stop.json"
    cmd = f"{common.PY} scripts/rounds/p01e-latency/summary.py {root(dataset)} --stop-rule {cell} {decision(dataset, cell):g} {out}"
    return (f"{cell}_stop_rule", cmd, str(out), [str(out)])


POINT_FILES = ("backend_s50.json", "backend_s50_lat.npy", DEEP_LAT, "throughput.json", "nodes.json", "DONE")


def expected(dataset, cell, budget):
    """Files (relative to RUNS/p01e-latency/<dataset>/) a complete call of the round must leave for this cell and budget."""
    files = [f"{cell}_nodes_check/{f}" for f in ("nodes_check.json", "DONE")]
    files += [f"{cell}_base/{f}" for f in POINT_FILES]
    files += [f"{cell}_b{budget:g}_node/{f}" for f in POINT_FILES]
    files += [f"{cell}_b{budget:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
    if budget == decision(dataset, cell):
        for phi in phis():
            tag = f"{cell}_b{budget:g}_phi{phi:g}"
            files += [f"{tag}_node/{f}" for f in POINT_FILES]
            files += [f"{tag}_ours/{f}" for f in ("ogreedy.json", "DONE")]
            files += [f"{tag}_replay/{f}" for f in ("replay.json", "DONE")]
    if is_last_budget(dataset, cell, budget):
        files += [f"{cell}_replay_ours/{f}" for f in ("replay.json", "DONE")]
        files += [f"{cell}_miss_fetch/{f}" for f in ("miss_fetch.json", "DONE")]
        files += [f"{cell}_stop_rule/{f}" for f in ("stop.json", "DONE")]
    return files
