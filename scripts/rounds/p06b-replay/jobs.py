"""p06b-replay (Phase 1, after the Phase 7 tuning): one replay per cell with every arm in one backend start:
none, ours@<b>, aker@<b>, proximity@<b>, qvcache@<b> for every budget of p01e-latency.

The tuned baselines' timed recordings (every request timed, replay-ready: the same json shape as ours, with a "timing" record)
are found by code in the outputs of the timed-Aker round (common.aker_timed_run) (aker.json of the timed aker and prox steps) and p04-qvcache (timed_<setting>.json
of the final setting) and written to <RUNS>/p06b-replay/<dataset>/timed_arms.json:
    {"<cell>@<budget>": {"aker": "<path>", "proximity": "<path>", "qvcache": "<path>"}}
RECAL_BASELINE_ARMS names a manifest of that shape instead. Missing recordings stop the round. With RECAL_DRY=1 a missing
recording is a stand-in (ours' recording under the baseline's name), which exercises the replay's arm plumbing only."""
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p06b-replay"


def _f01():
    spec = importlib.util.spec_from_file_location("f01_latency", Path(__file__).parent.parent / "p01e-latency" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F01 = _f01()
ARMS = ("aker", "proximity", "qvcache")
cells = F01.cells


def jobs(dataset, cell, budget, threads):
    return []


def manifest_path(dataset):
    return Path(os.environ.get("RECAL_BASELINE_ARMS", common.RUNS / RUN / dataset / "timed_arms.json"))


def qvcache_timed(cell, budget):
    """The timed recording of the final QVCache setting, or None."""
    import baseline_settings as bs
    final = bs.qv_cell_dir(cell, budget) / "final.json"
    if not final.exists() or not qvcache_meets_target(cell, budget):
        return None
    return bs.qv_cell_dir(cell, budget) / "runs" / f"timed_{json.loads(final.read_text())['setting']}.json"


def qvcache_meets_target(cell, budget):
    """False when the final setting misses the retention target: such a finalist is not an arm."""
    import baseline_settings as bs
    final = bs.qv_cell_dir(cell, budget) / "final.json"
    return bool(json.loads(final.read_text()).get("meets_target_fresh", False))


def qvcache_unmet(cell, budget):
    """True when QVCache has a final setting for the cell and it misses the target."""
    import baseline_settings as bs
    final = bs.qv_cell_dir(cell, budget) / "final.json"
    return final.exists() and not qvcache_meets_target(cell, budget)


def derive_table(dataset):
    """{"<cell>@<budget>": {arm: path}} from the f07 outputs that exist (an arm is left out when its recording is missing)."""
    f07 = _load(common.aker_timed_run(dataset))
    table = {}
    for cell, _ in F01.cells(dataset):
        for b in F01.budgets(dataset, cell):
            found = {
                "aker": f07.out_dir(dataset, cell, b, f07.bs.T0, 10, "aker") / "aker.json",
                "proximity": f07.out_dir(dataset, cell, b, f07.bs.T0, 10, "prox") / "aker.json",
                "qvcache": qvcache_timed(cell, b),
            }
            table[f"{cell}@{b:g}"] = {arm: str(p) for arm, p in found.items() if p is not None and Path(p).exists()}
    return table


def load_table(dataset):
    path = manifest_path(dataset)
    if "RECAL_BASELINE_ARMS" in os.environ:
        return json.loads(path.read_text()) if path.exists() else None
    table = derive_table(dataset)
    if not common.DRY:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table, indent=1))
    return table


def baseline_arms(dataset, cell):
    """{budget: {arm: path}} for the cell's replay budgets in this call of the round."""
    bs = F01.replay_budgets(dataset, cell)
    path = manifest_path(dataset)
    table = load_table(dataset)
    out = {}
    for b in bs:
        ours = str(F01.root(dataset) / f"{cell}_b{b:g}_ours" / "ogreedy.json")
        got = (table or {}).get(f"{cell}@{b:g}", {})
        if table is None or common.DRY and not got:
            if not common.DRY:
                raise SystemExit(f"no tuned baseline arms: {path} is missing")
            print(f"f01b: no tuned baseline recordings for {cell}@{b:g} ({path}); stand-ins (ours' recording) for {ARMS}", flush=True)
            out[b] = {arm: ours for arm in ARMS}
            continue
        missing = [arm for arm in ARMS if arm not in got]
        if missing == ["qvcache"] and qvcache_unmet(cell, b):
            print(f"p06b: no QVCache setting meets the target at {cell}@{b:g}: no qvcache arm", flush=True)
            missing = []
        if missing:
            raise SystemExit(f"{path}: {cell}@{b:g} lacks {missing}")
        out[b] = {arm: str(common.REPO / p) if not Path(p).is_absolute() else p for arm, p in got.items()}
    return out


def post(dataset, cell, budget, threads):
    if not F01.is_last_budget(dataset, cell, budget):
        return []
    arms = F01.multi_arms(dataset, cell, baseline_arms(dataset, cell))
    out = common.RUNS / RUN / dataset / f"{cell}_replay_all" / "replay.json"
    args = ["replay", "--cell", cell, "--out", out, "--check", F01.check_path(dataset, cell)] + sum([["--arm", a] for a in arms], [])
    steps = [(f"{cell}_replay_all", F01.drv(*args), str(out), [])]
    unmet = [b for b in F01.replay_budgets(dataset, cell) if qvcache_unmet(cell, b)]
    if unmet and not common.DRY:
        note = out.parent / "qvcache_unmet.json"
        text = json.dumps({"cell": cell, "budgets": unmet, "note": "no QVCache setting meets the retention target"})
        steps.append((f"{cell}_qvcache_unmet", f"echo '{text}' > {note}", str(note), []))
    return steps


def expected(dataset, cell, budget):
    return [f"{cell}_replay_all/{f}" for f in ("replay.json", "DONE")] if F01.is_last_budget(dataset, cell, budget) else []
