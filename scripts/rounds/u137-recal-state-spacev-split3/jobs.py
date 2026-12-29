"""u137-recal-state-spacev-split3: SPACEV memory-split ReCal runs (1%, seeds 0-2) with the complete state taken out of ReCal's part.

ReCal's untimed run of each split cell of p99zzs1-v6-spacev-latency (Zipf 0.6) and p99zzs9-v6-spacev099-latency (Zipf 0.99): same
command without the timing arguments, budget = phi * 1% minus the cell's largest complete state in those runs plus a 5% margin.
The node cache keeps its (1 - phi) share. Phi 0.25 for Zipf 0.6 is not rerun."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import v6rounds

RUN = "u137-recal-state-spacev-split3"
STOP_ON_FAILURE = False
DECISION = 0.01
MARGIN = 0.05
SEEDS = (0, 1, 2)
UNIT_BYTES = 10_000_000 * 100
# (round, cell) -> {phi: complete state in bytes of the source run}
SOURCES = {
    ("p99zzs1-v6-spacev-latency", "spacev-aker-0.6"): {0.5: 2_397_060, 0.75: 2_369_628},
    ("p99zzs9-v6-spacev099-latency", "spacev-aker-0.99"): {0.25: 1_606_132, 0.5: 1_536_660, 0.75: 1_496_996},
}
TIMING = re.compile(r" (timing_compose|timing_compose_every|timing_every)=\S+")


def cells(dataset):
    return [(cell, DECISION) for _, cell in SOURCES] if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def reduced_budget(phi, state):
    return round(phi * DECISION - state * (1 + MARGIN) / UNIT_BYTES, 9)


def post(dataset, cell, budget, threads):
    steps = []
    for (rnd, src_cell), states in SOURCES.items():
        if src_cell != cell:
            continue
        src = v6rounds.load(rnd)
        src.RUN = RUN
        for phi, state in states.items():
            for seed in SEEDS:
                name = f"{cell}_b{budget:g}_phi{phi:g}_ours_s{seed}"
                step = src.ours_step(dataset, name, cell, reduced_budget(phi, state), "unused.npy", budget)
                cmd = TIMING.sub("", step[1]).replace("--seed 0", f"--seed {seed}")
                assert f"--seed {seed}" in cmd
                steps.append((step[0], cmd, step[2], step[3]))
    return steps


def expected(dataset, cell, budget):
    names = [f"{cell}_b{budget:g}_phi{phi:g}_ours_s{seed}" for (_, c), s in SOURCES.items() if c == cell
             for phi in s for seed in SEEDS]
    return [f"{n}/{f}" for n in names for f in ("ogreedy.json", "DONE")]
