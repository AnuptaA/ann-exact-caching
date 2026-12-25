"""p99zzs1-v6-spacev-latency: ReCal's timed arms on SPACEV Zipf 0.6 under final-v6 (R = 128, max_ball_k = 100, the R = 128 labels):
single-client latency at 1% and 10% (and at 0.3% and 3%, ReCal only), the memory splits phi 0.25, 0.5 and 0.75 at the 1% decision
budget with their replays, and the throughput replay of 1% and 10% (arms none, node cache and ReCal in one invocation). DiskANN alone
and the node cache are p01e-latency's: the _base and _node latency files and the node check are read from its results and not
measured again (the replay's none and node arms run again in the same invocation as ReCal's). A miss is charged the _base deep
query latency of p01e-latency (R = 100 there; at R = 128 the query runs at the same list length L = 128). Timed steps, serial on an
idle instance."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import v6rounds

P01 = v6rounds.load("p01e-latency")
RUN = "p99zzs1-v6-spacev-latency"
CELL = v6rounds.CELL
STOP_ON_FAILURE = True
BUDGETS = (0.01, 0.1)
RECAL_ONLY = (0.03, 0.003)
OLD_RUN = "p01e-latency"


def old_root(dataset):
    """p01e-latency's results (a dry run reads the real ones: they are its inputs)."""
    return Path(os.environ.get("RECAL_FINAL_RUNS", "/data/runs/final")) / OLD_RUN / dataset


def root(dataset):
    return common.RUNS / RUN / dataset


def cells(dataset):
    if dataset != "spacev":
        return []
    return [(CELL, b) for b in BUDGETS + RECAL_ONLY]


def jobs(dataset, cell, budget, threads):
    return []


def last_budget():
    return BUDGETS[0] if common.DRY else RECAL_ONLY[-1]


def replay_budgets():
    return [b for b in P01.REPLAY_BUDGETS["spacev"] if not common.DRY or b == BUDGETS[0]]


def ours_step(dataset, name, cell, budget_run, lat_file, tune_budget):
    """ReCal timed at budget_run under final-v6: core_ef1 tuned for tune_budget as in p01e-latency, misses charged lat_file."""
    run_dir = root(dataset) / name
    sets = common.base_sets(cell, tune_budget, run_dir, None, len(common.block_cores("recal")), seed=0,
                            variant=P01.DEEP.variant(dataset))
    sets = [f"budget={budget_run:g}" if s.startswith("budget=") else s for s in sets]
    sets += [f"timing_compose={lat_file}", f"timing_compose_every={P01.compose_every()}",
             f"timing_every={P01.TIMING_EVERY}", "log_served=True"]
    sets = v6rounds.to_v6([f"preset={common.PRESET}"] + sets, cell)
    return (name, common.pin_command(common.run_command(sets), "recal"), str(run_dir / "ogreedy.json"), [])


def replay_step(dataset, name, cell, arms, budget=None, phi=None, node_budgets=()):
    out = root(dataset) / name / "replay.json"
    check = old_root(dataset) / f"{cell}_nodes_check" / "nodes_check.json"
    args = ["replay", "--cell", cell, "--out", out, "--check", check, "--k-deep", common.deep_for(cell)[0]]
    if budget is not None:
        args += ["--budget", budget]
    if phi is not None:
        args += ["--phi", phi]
    for b in node_budgets:
        args += ["--node-budget", f"{b:g}"]
    for arm in arms:
        args += ["--arm", arm]
    return (name, P01.drv(*args), str(out), [])


def post(dataset, cell, budget, threads):
    base_lat = old_root(dataset) / f"{cell}_base" / P01.DEEP_LAT
    steps = [ours_step(dataset, f"{cell}_b{budget:g}_ours", cell, budget, base_lat, budget)]
    if budget == BUDGETS[0]:
        for phi in P01.phis():
            tag = f"{cell}_b{budget:g}_phi{phi:g}"
            node_lat = old_root(dataset) / f"{tag}_node" / P01.DEEP_LAT
            steps.append(ours_step(dataset, f"{tag}_ours", cell, round(budget * phi, 8), node_lat, budget))
            ours = root(dataset) / f"{tag}_ours" / "ogreedy.json"
            steps.append(replay_step(dataset, f"{tag}_replay", cell, ["none", f"ours_phi{phi:g}={ours}"], budget, phi))
    if budget == last_budget():
        bs = replay_budgets()
        arms = ["none"] + [f"ours@{b:g}={root(dataset) / f'{cell}_b{b:g}_ours' / 'ogreedy.json'}" for b in bs]
        steps.append(replay_step(dataset, f"{cell}_replay_ours", cell, arms, node_budgets=bs))
    return steps


def expected(dataset, cell, budget):
    files = [f"{cell}_b{budget:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
    if budget == BUDGETS[0]:
        for phi in P01.phis():
            tag = f"{cell}_b{budget:g}_phi{phi:g}"
            files += [f"{tag}_ours/ogreedy.json", f"{tag}_replay/replay.json"]
    if budget == last_budget():
        files.append(f"{cell}_replay_ours/replay.json")
    return files
