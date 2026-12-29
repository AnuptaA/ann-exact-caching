"""u146-recal-state-timed-spacev: ReCal timed on SPACEV with the state kept outside M taken out of the budget.

First DiskANN alone is re-timed in the Zipf 0.6 base cell and compared with its p01e-latency timing (more than 3% apart stops
the round). Then, one step at a time: latency at 0.3%, 1% and 3% (Zipf 0.6) and 0.3% and 1% (Zipf 0.99), the throughput replay
at 1% of both Zipfs (none, equal-memory node cache, ReCal in one invocation), and the five memory-split latency cells (ReCal's
part is the budget). Commands are those of p99zzs1-v6-spacev-latency and p99zzs9-v6-spacev099-latency with only the budget
changed; misses are charged the earlier base (or node-cache) deep-query latency."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import v6rounds

RUN = "u146-recal-state-timed-spacev"
STOP_ON_FAILURE = True
HERE = f"scripts/rounds/{RUN}"
Z6, Z99 = "spacev-aker-0.6", "spacev-aker-0.99"
SRC = {Z6: v6rounds.load("p99zzs1-v6-spacev-latency"), Z99: v6rounds.load("p99zzs9-v6-spacev099-latency")}
for _mod in SRC.values():
    _mod.RUN = RUN
    _mod.P01.RUN = RUN
# cell -> {budget: reduced budget} (u098 / u100 spacev cells)
LATENCY = {
    Z6: {0.003: 0.000404420, 0.01: 0.007529613, 0.03: 0.027569687},
    Z99: {0.003: 0.001270857, 0.01: 0.008437737},
}
# cell -> {phi: ReCal part budget} (u140 / u142)
SPLIT = {
    Z6: {0.5: 0.00248309, 0.75: 0.00501189},
    Z99: {0.25: 0.000720142, 0.5: 0.00338651, 0.75: 0.00592815},
}
REPLAY_BUDGET = 0.01


def cells(dataset):
    return [(Z6, REPLAY_BUDGET)] if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def reference_steps(dataset):
    src = SRC[Z6]
    check = src.old_root(dataset) / f"{Z6}_nodes_check" / "nodes_check.json"
    out = src.root(dataset) / f"{Z6}_base_ref"
    args = ["point", "--cell", Z6, "--out", out, "--check", check]
    point = (f"{Z6}_base_ref", src.P01.drv(*args), str(out / "throughput.json"), [])
    report = src.root(dataset) / f"{Z6}_reference" / "reference.json"
    mode = "report" if common.DRY else "enforce"
    cmd = f"{common.PY} {HERE}/reference.py {src.old_root(dataset) / f'{Z6}_base'} {out} {report} {mode}"
    return [point, (f"{Z6}_reference", cmd, str(report), [])]


def latency_steps(dataset, cell):
    src = SRC[cell]
    base_lat = src.old_root(dataset) / f"{cell}_base" / src.P01.DEEP_LAT
    steps = []
    for tune, reduced in LATENCY[cell].items():
        steps.append(src.ours_step(dataset, f"{cell}_b{tune:g}_ours", cell, reduced, base_lat, tune))
    ours = src.root(dataset) / f"{cell}_b{REPLAY_BUDGET:g}_ours" / "ogreedy.json"
    steps.append(src.replay_step(dataset, f"{cell}_replay_ours", cell, ["none", f"ours@{REPLAY_BUDGET:g}={ours}"],
                                 node_budgets=[REPLAY_BUDGET]))
    return steps


def split_steps(dataset, cell):
    src = SRC[cell]
    steps = []
    for phi, reduced in SPLIT[cell].items():
        tag = f"{cell}_b{REPLAY_BUDGET:g}_phi{phi:g}"
        node_lat = src.old_root(dataset) / f"{tag}_node" / src.P01.DEEP_LAT
        steps.append(src.ours_step(dataset, f"{tag}_ours", cell, reduced, node_lat, REPLAY_BUDGET))
    return steps


def post(dataset, cell, budget, threads):
    steps = reference_steps(dataset)
    if common.DRY:
        return steps + latency_steps(dataset, Z6)[1:2] + latency_steps(dataset, Z6)[-1:] + split_steps(dataset, Z6)[:1]
    for z in (Z6, Z99):
        steps += latency_steps(dataset, z)
    for z in (Z6, Z99):
        steps += split_steps(dataset, z)
    return steps


def expected(dataset, cell, budget):
    files = [f"{Z6}_base_ref/{f}" for f in ("throughput.json", "DONE")] + [f"{Z6}_reference/reference.json"]
    for z in (Z6, Z99):
        for tune in LATENCY[z]:
            files += [f"{z}_b{tune:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
        files += [f"{z}_replay_ours/{f}" for f in ("replay.json", "DONE")]
        for phi in SPLIT[z]:
            files += [f"{z}_b{REPLAY_BUDGET:g}_phi{phi:g}_ours/{f}" for f in ("ogreedy.json", "DONE")]
    return files
