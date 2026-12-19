"""f01b-replay (Phase 1, after the Phase 7 tuning): one replay per cell with every arm in one backend start:
none, ours@<b>, aker@<b>, proximity@<b>, qvcache@<b> for every budget of f01-latency.

The tuned baselines' timed recordings (every request timed, replay-ready: the same json shape as ours, with a "timing" record)
are listed in a manifest written by Phase 7:
    RECAL_BASELINE_ARMS or <RUNS>/f07-baselines/<dataset>/timed_arms.json
    {"<cell>@<budget>": {"aker": "<path>", "proximity": "<path>", "qvcache": "<path>"}}   (paths absolute or relative to the repo)
Without a manifest (or with RECAL_DRY=1) every baseline arm is a stand-in: ours' recording under the baseline's name, which
exercises the replay's arm plumbing only. A missing manifest outside a dry run stops the round."""
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "f01b-replay"


def _f01():
    spec = importlib.util.spec_from_file_location("f01_latency", Path(__file__).parent.parent / "f01-latency" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F01 = _f01()
ARMS = ("aker", "proximity", "qvcache")
cells = F01.cells


def jobs(dataset, cell, budget, threads):
    return []


def manifest_path(dataset):
    return Path(os.environ.get("RECAL_BASELINE_ARMS", common.RUNS / "f07-baselines" / dataset / "timed_arms.json"))


def baseline_arms(dataset, cell):
    """{budget: {arm: path}} for the cell's budgets in this call of the round."""
    bs = F01.budgets(dataset, cell)[:1] if common.DRY else F01.budgets(dataset, cell)
    path = manifest_path(dataset)
    table = json.loads(path.read_text()) if path.exists() else None
    out = {}
    for b in bs:
        ours = str(F01.root(dataset) / f"{cell}_b{b:g}_ours" / "ogreedy.json")
        got = (table or {}).get(f"{cell}@{b:g}", {})
        if table is None or common.DRY and not got:
            if not common.DRY:
                raise SystemExit(f"no tuned baseline arms: {path} is missing (Phase 7 writes it)")
            print(f"f01b: no tuned baseline recordings for {cell}@{b:g} ({path}); stand-ins (ours' recording) for {ARMS}", flush=True)
            out[b] = {arm: ours for arm in ARMS}
            continue
        missing = [arm for arm in ARMS if arm not in got]
        if missing:
            raise SystemExit(f"{path}: {cell}@{b:g} lacks {missing}")
        out[b] = {arm: str(common.REPO / p) if not Path(p).is_absolute() else p for arm, p in got.items()}
    return out


def post(dataset, cell, budget, threads):
    if not F01.is_last_budget(dataset, cell, budget):
        return []
    arms = F01.multi_arms(dataset, cell, baseline_arms(dataset, cell))
    out = common.RUNS / RUN / dataset / f"{cell}_replay_all" / "replay.json"
    args = ["replay", "--cell", cell, "--out", out] + sum([["--arm", a] for a in arms], [])
    return [(f"{cell}_replay_all", F01.drv(*args), str(out), [])]


def expected(dataset, cell, budget):
    return [f"{cell}_replay_all/{f}" for f in ("replay.json", "DONE")] if F01.is_last_budget(dataset, cell, budget) else []
