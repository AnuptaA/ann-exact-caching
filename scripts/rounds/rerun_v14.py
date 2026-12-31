"""Real rounds on the v14 code: a stored run's sets or command is rerun with only the budget (and out) changed.

rerun_v14_specs.json holds one entry per stored run (sets or command from its job.json, budget as @B@). A round module calls
export() with the entries it runs. Sets-based entries run as ordinary jobs; command-based entries (timed recordings and a few
untimed runs) run one at a time as steps, pinned to the recal core block when timed. Replays use the new recordings."""
import json
import re
from pathlib import Path

import common

SPEC = {e["job"] + "|" + e["round"]: e for e in json.loads((Path(__file__).parent / "rerun_v14_specs.json").read_text())}
DRIVER = "scripts/rounds/p01e-latency/driver.py"
REPLAY_RUNNER = "scripts/rounds/replay_present.py"
STORED_PREFIX = re.compile(r"^PYTHONPATH=\. (taskset -c \S+ )?\S*python -u ")


def pick(**where):
    """Entries whose fields equal the given values (a tuple value matches any of its items)."""
    def ok(e):
        return all(e[k] in v if isinstance(v, tuple) else e[k] == v for k, v in where.items())
    return [e for e in SPEC.values() if ok(e)]


def run_dir(run, e):
    return common.RUNS / run / e["dir"] / e["job"]


def sets_of(run, e):
    return [f"out={run_dir(run, e)}" if s.startswith("out=") else s.replace("@B@", e["new_budget"]) for s in e["sets"]]


def command_of(run, e):
    cmd = STORED_PREFIX.sub("PYTHONPATH=. @PY@ -u ", e["command"].replace("@B@", e["new_budget"]))
    cmd = re.sub(r"--out \S+", "--out @OUT@", cmd)
    return cmd


def step_of(run, e):
    out = run_dir(run, e)
    cmd = command_of(run, e).replace("@PY@", common.PY).replace("@OUT@", str(out))
    if e["timed"]:
        cmd = common.pin_command(cmd, "recal")
    lat = e.get("lat")
    pre = ""
    if lat and lat.startswith("/data/runs/final/"):
        rel = lat.replace("/data/runs/final/", "runs/final/")
        pre = f'[ -s {lat} ] || aws s3 cp "s3://$RECAL_BUCKET/{rel}" {lat} --only-show-errors || exit 1; '
    elif lat:
        pre = f"[ -s {lat} ] || {{ echo missing {lat}; exit 1; }}; "
    return (e["job"], f"bash -c '{pre}{cmd}'", str(out / "ogreedy.json"), [])


def replay_step(run, dataset, cell, budget, rec, checks, ours_only=False):
    """Throughput replay of DiskANN alone, the equal-memory node cache and ReCal's new recording (ours_only: ReCal's only)."""
    root = common.RUNS / run / dataset
    check = next((p for p in checks if p.exists()), checks[0])
    out = root / f"{cell}_b{budget}_replay" / "replay.json"
    arms = "" if ours_only else f" --node-budget {budget} --arm none"
    args = f"replay --cell {cell} --out {out} --check {check}{arms} --arm ours@{budget}={rec}"
    return (f"{cell}_b{budget}_replay", f"{common.PY} {REPLAY_RUNNER} {common.PY} {DRIVER} {args}", str(out), [])


def export(ns, run, entries, replays=(), anchor_run=None, ours_only=False):
    """entries: spec entries to run (each has its dataset folder, e["dir"]); replays: (dataset, cell, budget string, job name of
    the recording) in run order."""
    by_job = {e["job"]: e for e in entries}

    def of(ds):
        return [e for e in entries if e["dir"] == ds]

    def cells(ds):
        return [("rerun-v14", 0.0)] if of(ds) else []

    def jobs(ds, cell, budget, threads):
        return [(e["job"], sets_of(run, e)) for e in of(ds) if "sets" in e]

    def post(ds, cell, budget, threads):
        steps = [step_of(run, e) for e in of(ds) if "sets" not in e]
        for rds, rcell, b, job in replays:
            if rds != ds:
                continue
            checks = [common.RUNS / "p01e-latency" / ds / f"{rcell}_nodes_check" / "nodes_check.json"]
            if anchor_run:
                checks.append(common.RUNS / anchor_run / ds / f"{rcell}_nodes_check" / "nodes_check.json")
            steps.append(replay_step(run, ds, rcell, b, run_dir(run, by_job[job]) / "ogreedy.json", checks, ours_only))
        return steps

    def expected(ds, cell, budget):
        files = [f"{e['job']}/ogreedy.json" for e in of(ds)]
        return files + [f"{rcell}_b{b}_replay/replay.json" for rds, rcell, b, _ in replays if rds == ds]

    ns.update(RUN=run, STOP_ON_FAILURE=False, cells=cells, jobs=jobs, post=post, expected=expected)
