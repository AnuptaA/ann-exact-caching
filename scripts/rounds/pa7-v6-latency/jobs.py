"""pa7-v6-latency: ReCal's timed arms on LAION under the final-v6 preset (R = 250, max_ball_k = 200, abstention restart): single-client
latency at every budget (_ours, misses charged the DiskANN deep query of the base node cache), the memory splits phi = 0.25, 0.5 and
0.75 at the decision budget (_ours and _replay), and one replay per cell with every arm in one backend start (_replay_all: none,
node@b, ours@b, aker@b, proximity@b, qvcache@b at 1% and 10%; a miss fetches the deep list k = R). DiskANN alone, the node cache and the
baselines' recordings are p01e-latency's and p06b-replay's and stay as they are (a deep query costs the same as a normal one,
p70-rcost). Timed steps, serial on an idle instance. Dry runs measure their own base and node points (no real results there)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import laion_v6 as v6

RUN = "pa7-v6-latency"
P01 = v6.load("p01e-latency")
P01.RUN = RUN
P06B = v6.load("p06b-replay")
P06B.F01 = P01
STOP_ON_FAILURE = True
OLD = "p01e-latency"
cells = P01.cells


def jobs(dataset, cell, budget, threads):
    return []


def old_root(dataset):
    """Where DiskANN alone, the node points and the node check are read: p01e-latency's results; a dry run uses its own."""
    return P01.root(dataset) if common.DRY else common.RUNS / OLD / dataset


def check_path(dataset, cell):
    return old_root(dataset) / f"{cell}_nodes_check" / "nodes_check.json"


def ours_step(dataset, name, cell, budget_run, lat_file, threads, tune_budget):
    run_dir = P01.root(dataset) / name
    sets = common.base_sets(cell, tune_budget, run_dir, None, len(common.block_cores("recal")), seed=0,
                            variant=P01.DEEP.variant(dataset))
    sets = [f"budget={budget_run:g}" if s.startswith("budget=") else s for s in sets]
    sets += [f"timing_compose={lat_file}", f"timing_compose_every={P01.compose_every()}", f"timing_every={P01.TIMING_EVERY}",
             "log_served=True"]
    cmd = common.pin_command(common.run_command(v6.convert(["preset=final"] + sets)), "recal")
    return (name, cmd, str(run_dir / "ogreedy.json"), [])


def replay_step(dataset, name, cell, arms, budget=None, phi=None, node_budgets=()):
    out = P01.root(dataset) / name / "replay.json"
    args = ["replay", "--cell", cell, "--out", out, "--check", check_path(dataset, cell), "--k-deep", deep_r(cell)]
    if budget is not None:
        args += ["--budget", budget]
    if phi is not None:
        args += ["--phi", phi]
    for b in node_budgets:
        args += ["--node-budget", f"{b:g}"]
    for arm in arms:
        args += ["--arm", arm]
    return (name, P01.drv(*args), str(out), [])


def deep_r(cell):
    return common.deep_for(cell)[0]


def own_prerequisites(dataset, cell, budget):
    """Dry run only: the check and the base, node and memory-split node points that the real run reads from p01e-latency."""
    steps = [P01.check_step(dataset, cell)]
    if budget == P01.budgets(dataset, cell)[0]:
        steps.append(P01.point_step(dataset, f"{cell}_base", cell, None))
    steps.append(P01.point_step(dataset, f"{cell}_b{budget:g}_node", cell, budget, 0.0))
    if budget == P01.decision(dataset, cell):
        steps += [P01.point_step(dataset, f"{cell}_b{budget:g}_phi{p:g}_node", cell, budget, p) for p in P01.phis()]
    return steps


def post(dataset, cell, budget, threads):
    steps = own_prerequisites(dataset, cell, budget) if common.DRY else []
    base_lat = old_root(dataset) / f"{cell}_base" / P01.DEEP_LAT
    steps.append(ours_step(dataset, f"{cell}_b{budget:g}_ours", cell, budget, base_lat, threads, budget))
    if budget == P01.decision(dataset, cell):
        for phi in P01.phis():
            tag = f"{cell}_b{budget:g}_phi{phi:g}"
            node_lat = old_root(dataset) / f"{tag}_node" / P01.DEEP_LAT
            steps.append(ours_step(dataset, f"{tag}_ours", cell, round(budget * phi, 8), node_lat, threads, budget))
            ours = P01.root(dataset) / f"{tag}_ours" / "ogreedy.json"
            steps.append(replay_step(dataset, f"{tag}_replay", cell, ["none", f"ours_phi{phi:g}={ours}"], budget, phi))
    if P01.is_last_budget(dataset, cell, budget):
        arms = P01.multi_arms(dataset, cell, P06B.baseline_arms(dataset, cell))
        steps.append(replay_step(dataset, f"{cell}_replay_all", cell, arms, node_budgets=P01.replay_budgets(dataset, cell)))
    return steps


def expected(dataset, cell, budget):
    files = [f"{cell}_b{budget:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
    if budget == P01.decision(dataset, cell):
        for phi in P01.phis():
            tag = f"{cell}_b{budget:g}_phi{phi:g}"
            files += [f"{tag}_ours/{f}" for f in ("ogreedy.json", "DONE")] + [f"{tag}_replay/{f}" for f in ("replay.json", "DONE")]
    if P01.is_last_budget(dataset, cell, budget):
        files += [f"{cell}_replay_all/{f}" for f in ("replay.json", "DONE")]
    return files
