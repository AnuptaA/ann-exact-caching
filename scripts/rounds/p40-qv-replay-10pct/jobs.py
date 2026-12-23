"""p40-qv-replay-10pct (SPACEV): the throughput replay of QVCache at 10% for spacev-aker-0.6 and spacev-aker-0.99.

p06b-replay left QVCache out of these two replays because its final setting missed the retention target (0.863 and 0.752). QVCache
is reported as it runs, so the replay is run here with the setting already in final.json (no retuning) and its timed recording from
p04-qvcache. The replay has three arms in one backend start: none (no cache) and ours@0.1 (the same recording as in the p06b replay
of the cell), to check that the numbers are comparable with that replay, and qvcache@0.1. ours comes before qvcache because the
driver reads the warm-up from the first recorded arm and QVCache's recording does not carry it. The finished p06b replays are not
rerun or changed.
Timed: run it with nothing else on the machine."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p40-qv-replay-10pct"
BUDGET = 0.1
CELLS = ("spacev-aker-0.6", "spacev-aker-0.99")


def _p06b():
    spec = importlib.util.spec_from_file_location("p06b_jobs", Path(__file__).parent.parent / "p06b-replay" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P06B = _p06b()
F01 = P06B.F01


def cells(dataset):
    return [(cell, BUDGET) for cell in CELLS] if dataset == "spacev" else []


def jobs(dataset, cell, budget, threads):
    return []


def post(dataset, cell, budget, threads):
    recording = P06B.qvcache_timed(cell, budget)
    if recording is None or not (common.REPO / recording).exists():
        raise SystemExit(f"no timed QVCache recording for {cell}@{budget:g}: {recording}")
    ours = F01.root(dataset) / f"{cell}_b{budget:g}_ours" / "ogreedy.json"
    out = common.RUNS / RUN / dataset / f"{cell}_replay_qv10" / "replay.json"
    args = ["replay", "--cell", cell, "--out", out, "--check", F01.check_path(dataset, cell),
            "--arm", "none", "--arm", f"ours@{budget:g}={ours}", "--arm", f"qvcache@{budget:g}={common.REPO / recording}"]
    return [(f"{cell}_replay_qv10", F01.drv(*args), str(out), [])]


def expected(dataset, cell, budget):
    return [f"{cell}_replay_qv10/{f}" for f in ("replay.json", "DONE")]
